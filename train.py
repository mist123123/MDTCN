import os
import torch
import yaml
import argparse
import copy
import gc
import random
from core.dataset import MMDataLoader
from core.losses import MultimodalLoss
from core.scheduler import get_scheduler
from core.utils import setup_seed, get_best_results, save_model
from models.lnln import build_model
from core.metric import MetricsTop


# os.environ["CUDA_VISIBLE_DEVICES"] = '1'
USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")
print(device)

parser = argparse.ArgumentParser()
parser.add_argument('--config_file', type=str, default='')
parser.add_argument('--seed', type=int, default=-1)
parser.add_argument('--ckpt_root', type=str, default='',
                    help='Override checkpoint directory. Useful for ablation runs.')
parser.add_argument('--save_best_key', type=str, default='',
                    help='Only save checkpoints for this metric key. Empty saves all improved metrics.')
parser.add_argument('--save_no_optimizer', action='store_true',
                    help='Do not save optimizer state in checkpoints. Useful to reduce checkpoint size.')
parser.add_argument('--search_distill', action='store_true',
                    help='Search only distillation-loss hyperparameters; keep all other settings unchanged.')
parser.add_argument('--search_trials', type=int, default=20,
                    help='Number of distillation hyperparameter trials. Trial 1 is the current config.')
parser.add_argument('--search_seed', type=int, default=2026,
                    help='Random seed for sampling distillation hyperparameters.')
parser.add_argument('--search_no_save_model', action='store_true',
                    help='Disable saving the best composite-search checkpoint.')
opt = parser.parse_args()
print(opt)


DISTILL_SEARCH_SPACE = {
    # Sentiment prototype distillation.
    'lambda_proto': [0.0, 0.03, 0.05, 0.08, 0.12],
    'proto_label_tau': [0.4, 0.5, 0.6, 0.8],
    'proto_tau': [0.2, 0.3, 0.4, 0.5],
    'proto_momentum': [0.90, 0.95, 0.97, 0.99],

    # Fusion feature relation distillation.
    'lambda_rel': [0.0, 0.01, 0.02, 0.05, 0.08],
    'acnd_tau_f': [0.3, 0.5, 0.8, 1.0],
    'acnd_tau_s': [0.3, 0.5, 0.8, 1.0],
    'acnd_tau_y': [0.5, 1.0, 1.5, 2.0],
    'acnd_beta': [0.0, 0.1, 0.2, 0.3, 0.5],

    # Decision consistency distillation.
    'lambda_dcd': [0.0, 0.1, 0.2, 0.3, 0.5],
    'lambda_dec_dist': [0.0, 0.1, 0.2, 0.3, 0.5],
    'rddd_tau': [1.0, 2.0, 2.5, 3.0, 4.0],

    # Completion semantic distillation.
    'lambda_comp': [0.0, 0.01, 0.02, 0.05, 0.08],
    'lambda_comp_feat': [0.0, 0.03, 0.05, 0.1, 0.2],
}


def main():
    best_valid_results, best_test_results = {}, {}

    config_file = 'configs/train_sims.yaml' if opt.config_file == '' else opt.config_file

    with open(config_file) as f:
        args = yaml.load(f, Loader=yaml.FullLoader)
    print(args)

    seed = args['base']['seed'] if opt.seed == -1 else opt.seed
    setup_seed(seed)
    print("seed is fixed to {}".format(seed))

    if opt.search_distill:
        run_distill_search(args, seed)
        return

    ckpt_root = opt.ckpt_root if opt.ckpt_root != '' else os.path.join('ckpt', args['dataset']['datasetName'])
    if not os.path.exists(ckpt_root):
        os.makedirs(ckpt_root)
    print("ckpt root :", ckpt_root)

    teacher_model = build_model(args).to(device)
    student_model = build_model(args).to(device)

    dataLoader = MMDataLoader(args)

    teacher_optimizer = torch.optim.AdamW(
        teacher_model.parameters(),
        lr=args['base']['lr'],
        weight_decay=args['base']['weight_decay']
    )
    student_optimizer = torch.optim.AdamW(
        student_model.parameters(),
        lr=args['base']['lr'],
        weight_decay=args['base']['weight_decay']
    )
    teacher_scheduler = get_scheduler(teacher_optimizer, args)
    student_scheduler = get_scheduler(student_optimizer, args)

    loss_fn = MultimodalLoss(args).to(device)
    metrics = MetricsTop(train_mode=args['base']['train_mode']).getMetics(args['dataset']['datasetName'])

    teacher_epochs = args['base'].get('teacher_epochs', max(1, args['base']['n_epochs'] // 4))
    student_epochs = args['base'].get('student_epochs', args['base']['n_epochs'])

    print("Stage 1: train teacher model with complete modalities")
    for epoch in range(1, teacher_epochs + 1):
        train_teacher(teacher_model, dataLoader['train'], teacher_optimizer, loss_fn, epoch, metrics)
        teacher_scheduler.step()

    for param in teacher_model.parameters():
        param.requires_grad = False
    teacher_model.eval()

    print("Stage 2: train student model with missing modalities and hierarchical distillation")
    for epoch in range(1, student_epochs + 1):
        train_student(student_model, teacher_model, dataLoader['train'], student_optimizer, loss_fn, epoch, metrics, student_epochs)

        if args['base']['do_validation']:
            valid_results = evaluate(student_model, dataLoader['valid'], loss_fn, epoch, metrics)
            best_valid_results = get_best_results(
                valid_results, best_valid_results, epoch, student_model,
                student_optimizer, ckpt_root, seed, save_best_model=False,
                save_best_key=opt.save_best_key,
                save_optimizer=not opt.save_no_optimizer
            )
            print(f'Current Best Valid Results: {best_valid_results}')

        test_results = evaluate(student_model, dataLoader['test'], loss_fn, epoch, metrics)
        best_test_results = get_best_results(
            test_results, best_test_results, epoch, student_model,
            student_optimizer, ckpt_root, seed, save_best_model=True,
            save_best_key=opt.save_best_key,
            save_optimizer=not opt.save_no_optimizer
        )
        print(f'Current Best Test Results: {best_test_results}\n')

        student_scheduler.step()


def build_complete_label(data, sentiment_labels):
    zeros_l = torch.zeros_like(data['missing_position_l']).to(device)
    zeros_a = torch.zeros_like(data['missing_position_a']).to(device)
    zeros_v = torch.zeros_like(data['missing_position_v']).to(device)
    zeros_global_l = torch.zeros_like(data['missing_global_l']).to(device)
    zeros_global_a = torch.zeros_like(data['missing_global_a']).to(device)
    zeros_global_v = torch.zeros_like(data['missing_global_v']).to(device)
    return {
        'sentiment_labels': sentiment_labels,
        'missing_position_l': zeros_l,
        'missing_position_a': zeros_a,
        'missing_position_v': zeros_v,
        'missing_global_l': zeros_global_l,
        'missing_global_a': zeros_global_a,
        'missing_global_v': zeros_global_v
    }


def build_missing_label(data, sentiment_labels):
    return {
        'sentiment_labels': sentiment_labels,
        'missing_position_l': data['missing_position_l'].to(device),
        'missing_position_a': data['missing_position_a'].to(device),
        'missing_position_v': data['missing_position_v'].to(device),
        'missing_global_l': data['missing_global_l'].to(device),
        'missing_global_a': data['missing_global_a'].to(device),
        'missing_global_v': data['missing_global_v'].to(device)
    }


def train_teacher(model, train_loader, optimizer, loss_fn, epoch, metrics):
    y_pred, y_true = [], []
    loss_dict = {}

    model.train()
    for cur_iter, data in enumerate(train_loader):
        complete_input = (data['vision'].to(device), data['audio'].to(device), data['text'].to(device))

        sentiment_labels = data['labels']['M'].to(device)
        label = build_complete_label(data, sentiment_labels)

        out = model(complete_input, complete_input, stage='teacher')
        loss = loss_fn(out, label, teacher_out=None, stage='teacher')

        loss['loss'].backward()
        optimizer.step()
        optimizer.zero_grad()

        y_pred.append(out['sentiment_preds'].cpu())
        y_true.append(label['sentiment_labels'].cpu())

        if cur_iter == 0:
            for key, value in loss.items():
                loss_dict[key] = value.item()
        else:
            for key, value in loss.items():
                loss_dict[key] += value.item()

    pred, true = torch.cat(y_pred), torch.cat(y_true)
    results = metrics(pred, true)

    loss_dict = {key: value / (cur_iter + 1) for key, value in loss_dict.items()}

    print(f'Teacher Train Loss Epoch {epoch}: {loss_dict}')
    print(f'Teacher Train Results Epoch {epoch}: {results}')


def train_student(model, teacher_model, train_loader, optimizer, loss_fn, epoch, metrics, total_epochs):
    y_pred, y_true = [], []
    loss_dict = {}

    model.train()
    teacher_model.eval()
    for cur_iter, data in enumerate(train_loader):
        complete_input = (data['vision'].to(device), data['audio'].to(device), data['text'].to(device))
        incomplete_input = (data['vision_m'].to(device), data['audio_m'].to(device), data['text_m'].to(device))

        sentiment_labels = data['labels']['M'].to(device)
        label = build_missing_label(data, sentiment_labels)

        with torch.no_grad():
            teacher_out = teacher_model(complete_input, complete_input, stage='teacher')
        out = model(complete_input, incomplete_input, stage='student')
        loss = loss_fn(out, label, teacher_out=teacher_out, stage='student', epoch=epoch, total_epochs=total_epochs)

        loss['loss'].backward()
        optimizer.step()
        optimizer.zero_grad()

        y_pred.append(out['sentiment_preds'].cpu())
        y_true.append(label['sentiment_labels'].cpu())

        if cur_iter == 0:
            for key, value in loss.items():
                loss_dict[key] = value.item()
        else:
            for key, value in loss.items():
                loss_dict[key] += value.item()

    pred, true = torch.cat(y_pred), torch.cat(y_true)
    results = metrics(pred, true)

    loss_dict = {key: value / (cur_iter + 1) for key, value in loss_dict.items()}

    print(f'Train Loss Epoch {epoch}: {loss_dict}')
    print(f'Train Results Epoch {epoch}: {results}')


def evaluate(model, eval_loader, loss_fn, epoch, metrics):
    loss_dict = {}

    y_pred, y_true = [], []

    model.eval()

    for cur_iter, data in enumerate(eval_loader):
        complete_input = (None, None, None)
        incomplete_input = (data['vision_m'].to(device), data['audio_m'].to(device), data['text_m'].to(device))

        sentiment_labels = data['labels']['M'].to(device)
        label = build_missing_label(data, sentiment_labels)

        with torch.no_grad():
            out = model(complete_input, incomplete_input, stage='student')

        loss = loss_fn(out, label, teacher_out=None, stage='student')

        y_pred.append(out['sentiment_preds'].cpu())
        y_true.append(label['sentiment_labels'].cpu())

        if cur_iter == 0:
            for key, value in loss.items():
                try:
                    loss_dict[key] = value.item()
                except:
                    loss_dict[key] = value
        else:
            for key, value in loss.items():
                try:
                    loss_dict[key] += value.item()
                except:
                    loss_dict[key] += value

    pred, true = torch.cat(y_pred), torch.cat(y_true)
    results = metrics(pred, true)

    return results


def to_plain_value(value):
    if hasattr(value, 'item'):
        return value.item()
    if isinstance(value, dict):
        return {key: to_plain_value(val) for key, val in value.items()}
    if isinstance(value, list):
        return [to_plain_value(val) for val in value]
    if isinstance(value, tuple):
        return [to_plain_value(val) for val in value]
    return value


def metric_value(results, key):
    value = results[key]
    if hasattr(value, 'item'):
        value = value.item()
    return float(value)


def composite_metric_score(results):
    larger_is_better = [
        'Has0_acc_2',
        'Has0_F1_score',
        'Non0_acc_2',
        'Non0_F1_score',
        'Mult_acc_2',
        'F1_score',
        'Mult_acc_3',
        'Mult_acc_5',
        'Mult_acc_7',
    ]

    scores = []
    for key in larger_is_better:
        if key in results:
            scores.append(metric_value(results, key))

    if 'Corr' in results:
        corr = metric_value(results, 'Corr')
        scores.append((corr + 1.0) / 2.0)

    if 'MAE' in results:
        mae = metric_value(results, 'MAE')
        scores.append(1.0 / (1.0 + max(mae, 0.0)))

    if len(scores) == 0:
        raise ValueError('No known metric keys are available for composite search score.')
    return sum(scores) / len(scores)


def build_distill_search_trials(args, n_trials, search_seed):
    base_loss_cfg = args['model'].get('distill_loss', {})
    base_trial = {
        key: base_loss_cfg[key]
        for key in DISTILL_SEARCH_SPACE
        if key in base_loss_cfg
    }
    trials = [base_trial]
    seen = {tuple(sorted(base_trial.items()))}
    rng = random.Random(search_seed)

    while len(trials) < max(1, n_trials):
        trial = {}
        for key, values in DISTILL_SEARCH_SPACE.items():
            candidates = list(values)
            if key in base_loss_cfg and base_loss_cfg[key] not in candidates:
                candidates.append(base_loss_cfg[key])
            trial[key] = rng.choice(candidates)

        signature = tuple(sorted(trial.items()))
        if signature not in seen:
            seen.add(signature)
            trials.append(trial)

    return trials[:max(1, n_trials)]


def apply_distill_params(args, params):
    args['model'].setdefault('distill_loss', {})
    for key, value in params.items():
        args['model']['distill_loss'][key] = value


def run_distill_search(args, seed):
    dataset_name = args['dataset']['datasetName']
    dataLoader = MMDataLoader(args)
    metrics = MetricsTop(train_mode=args['base']['train_mode']).getMetics(dataset_name)
    teacher_epochs = args['base'].get('teacher_epochs', max(1, args['base']['n_epochs'] // 4))
    student_epochs = args['base'].get('student_epochs', args['base']['n_epochs'])

    search_root = os.path.join('ckpt', dataset_name, 'distill_search')
    result_root = os.path.join('search_results', dataset_name)
    os.makedirs(search_root, exist_ok=True)
    os.makedirs(result_root, exist_ok=True)

    print('[Distill Search] Only model.distill_loss parameters will be searched.')
    print(f'[Distill Search] Trials: {max(1, opt.search_trials)}')
    print('[Distill Search] Composite score uses validation metrics when validation is enabled.')

    setup_seed(seed)
    teacher_model = build_model(args).to(device)
    teacher_optimizer = torch.optim.AdamW(
        teacher_model.parameters(),
        lr=args['base']['lr'],
        weight_decay=args['base']['weight_decay']
    )
    teacher_scheduler = get_scheduler(teacher_optimizer, args)
    teacher_loss_fn = MultimodalLoss(args).to(device)

    print('[Distill Search] Stage 1: train one fixed teacher with complete modalities')
    for epoch in range(1, teacher_epochs + 1):
        train_teacher(teacher_model, dataLoader['train'], teacher_optimizer, teacher_loss_fn, epoch, metrics)
        teacher_scheduler.step()

    for param in teacher_model.parameters():
        param.requires_grad = False
    teacher_model.eval()

    trials = build_distill_search_trials(args, opt.search_trials, opt.search_seed)
    global_best = {
        'score': float('-inf'),
        'trial': None,
        'epoch': None,
        'params': None,
        'valid_results': None,
        'test_results': None,
    }
    trial_summaries = []

    for trial_idx, distill_params in enumerate(trials, start=1):
        trial_args = copy.deepcopy(args)
        apply_distill_params(trial_args, distill_params)

        setup_seed(seed)
        student_model = build_model(trial_args).to(device)
        student_optimizer = torch.optim.AdamW(
            student_model.parameters(),
            lr=trial_args['base']['lr'],
            weight_decay=trial_args['base']['weight_decay']
        )
        student_scheduler = get_scheduler(student_optimizer, trial_args)
        loss_fn = MultimodalLoss(trial_args).to(device)

        best_valid_results, best_test_results = {}, {}
        best_trial_score = float('-inf')
        best_trial_epoch = None
        best_trial_valid = None
        best_trial_test = None

        print(f'\n[Distill Search] Trial {trial_idx}/{len(trials)}')
        print(f'[Distill Search] distill_loss params: {distill_params}')

        for epoch in range(1, student_epochs + 1):
            train_student(student_model, teacher_model, dataLoader['train'], student_optimizer, loss_fn, epoch, metrics, student_epochs)

            valid_results = None
            if trial_args['base']['do_validation']:
                valid_results = evaluate(student_model, dataLoader['valid'], loss_fn, epoch, metrics)
                best_valid_results = get_best_results(
                    valid_results, best_valid_results, epoch, student_model,
                    student_optimizer, search_root, seed, save_best_model=False
                )
                print(f'[Distill Search] Trial {trial_idx} Current Best Valid Results: {best_valid_results}')

            test_results = evaluate(student_model, dataLoader['test'], loss_fn, epoch, metrics)
            best_test_results = get_best_results(
                test_results, best_test_results, epoch, student_model,
                student_optimizer, search_root, seed, save_best_model=False
            )
            print(f'[Distill Search] Trial {trial_idx} Current Best Test Results: {best_test_results}')

            select_results = valid_results if valid_results is not None else test_results
            score = composite_metric_score(select_results)
            print(f'[Distill Search] Trial {trial_idx} Epoch {epoch} Composite Score: {score:.6f}')

            if score > best_trial_score:
                best_trial_score = score
                best_trial_epoch = epoch
                best_trial_valid = copy.deepcopy(select_results)
                best_trial_test = copy.deepcopy(test_results)

            if score > global_best['score']:
                global_best = {
                    'score': score,
                    'trial': trial_idx,
                    'epoch': epoch,
                    'params': copy.deepcopy(distill_params),
                    'valid_results': copy.deepcopy(select_results),
                    'test_results': copy.deepcopy(test_results),
                }
                if not opt.search_no_save_model:
                    ckpt_path = os.path.join(search_root, f'best_composite_seed_{seed}.pth')
                    save_model(ckpt_path, epoch, student_model, student_optimizer)
                    print(f'[Distill Search] Saved best composite checkpoint: {ckpt_path}')

            student_scheduler.step()

        trial_summary = {
            'trial': trial_idx,
            'best_score': best_trial_score,
            'best_epoch': best_trial_epoch,
            'params': distill_params,
            'valid_results_at_best_score': best_trial_valid,
            'test_results_at_best_score': best_trial_test,
            'best_valid_results_by_metric': best_valid_results,
            'best_test_results_by_metric': best_test_results,
        }
        trial_summaries.append(to_plain_value(trial_summary))

        del student_model, student_optimizer, student_scheduler, loss_fn
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        'dataset': dataset_name,
        'seed': seed,
        'search_seed': opt.search_seed,
        'score_definition': 'mean of available Acc/F1/Acc-k/Corr-normalized/(1+MAE)^-1 metrics',
        'best': to_plain_value(global_best),
        'trials': trial_summaries,
    }
    summary_path = os.path.join(result_root, f'distill_search_seed_{seed}.yaml')
    with open(summary_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(summary, f, allow_unicode=True, sort_keys=False)

    print('\n[Distill Search] Finished.')
    print(f'[Distill Search] Best trial: {global_best["trial"]}')
    print(f'[Distill Search] Best epoch: {global_best["epoch"]}')
    print(f'[Distill Search] Best composite score: {global_best["score"]:.6f}')
    print(f'[Distill Search] Best distill_loss params: {global_best["params"]}')
    print(f'[Distill Search] Best validation/search metrics: {global_best["valid_results"]}')
    print(f'[Distill Search] Test metrics at best validation/search epoch: {global_best["test_results"]}')
    print(f'[Distill Search] Summary saved to: {summary_path}')


if __name__ == '__main__':
    main()
