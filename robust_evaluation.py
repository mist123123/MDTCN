import os
import torch
import yaml
import argparse
import numbers
import numpy as np
from core.dataset import MMDataEvaluationLoader
from models.lnln import build_model
from core.metric import MetricsTop


# os.environ["CUDA_VISIBLE_DEVICES"] = '2'
USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")
print(device)

parser = argparse.ArgumentParser() 
parser.add_argument('--config_file', type=str, default='') 
parser.add_argument('--key_eval', type=str, default='') 
parser.add_argument('--seeds', nargs='+', type=int, default=[1111, 1112, 1113],
                    metavar='SEED',
                    help='Checkpoint seeds to summarize. Accepts one or more seeds. Default: 1111 1112 1113.')
parser.add_argument('--missing_seed', type=int, default=None,
                    help='Seed for generating evaluation missing masks. Default: config base.seed.')
opt = parser.parse_args()
print(opt)


def load_checkpoint(path):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    return checkpoint.get('state_dict', checkpoint)


def summarize_metrics(results_list):
    summary_results = {}
    metric_keys = []
    for results in results_list:
        for key in results:
            if key not in metric_keys:
                metric_keys.append(key)

    for key in metric_keys:
        values = [
            float(results[key])
            for results in results_list
            if key in results and isinstance(results[key], numbers.Number)
        ]
        if len(values) > 0:
            summary_results[key] = {
                'avg': float(np.mean(values)),
                'std': float(np.std(values, ddof=0)),
            }
    return summary_results


def format_metric(summary_results, key):
    metric = summary_results[key]
    return f'{key}_avg: {metric["avg"]}, {key}_std: {metric["std"]}'


def print_summary_results(dataset_name, key_eval, cur_r, summary_results):
    if dataset_name == 'sims':
        if key_eval == 'Mult_acc_2':
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {format_metric(summary_results, "Mult_acc_2")}, {format_metric(summary_results, "F1_score")}')
        elif key_eval == 'Mult_acc_3':
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {format_metric(summary_results, "Mult_acc_3")}')
        elif key_eval == 'Mult_acc_5':
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {format_metric(summary_results, "Mult_acc_5")}')
        elif key_eval == 'MAE' or key_eval == 'Corr':
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {format_metric(summary_results, "MAE")}, {format_metric(summary_results, "Corr")}')
        else:
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {summary_results}')
    else:
        if key_eval == 'Has0_acc_2':
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {format_metric(summary_results, "Has0_acc_2")}, {format_metric(summary_results, "Has0_F1_score")}')
        elif key_eval == 'Non0_acc_2':
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {format_metric(summary_results, "Non0_acc_2")}, {format_metric(summary_results, "Non0_F1_score")}')
        elif key_eval == 'Mult_acc_5':
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {format_metric(summary_results, "Mult_acc_5")}')
        elif key_eval == 'Mult_acc_7':
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {format_metric(summary_results, "Mult_acc_7")}')
        elif key_eval == 'MAE' or key_eval == 'Corr':
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {format_metric(summary_results, "MAE")}, {format_metric(summary_results, "Corr")}')
        else:
            print(f'key_eval: {key_eval}, missing rate: {cur_r}, {summary_results}')


def main():
    config_file = 'configs/eval_sims.yaml' if opt.config_file == '' else opt.config_file
    
    with open(config_file) as f:
        args = yaml.load(f, Loader=yaml.FullLoader)
    print(args)

    dataset_name = args['dataset']['datasetName']
    key_eval = args['base']['key_eval'] if opt.key_eval == '' else opt.key_eval
    missing_seed = args['base']['seed'] if opt.missing_seed is None else opt.missing_seed

    model = build_model(args).to(device)
    metrics = MetricsTop(train_mode = args['base']['train_mode']).getMetics(dataset_name)

    missing_rate_list = [0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    print(f'Robust evaluation checkpoint seeds: {opt.seeds}')
    print(f'Robust evaluation missing-mask seed: {missing_seed}')
    for cur_r in missing_rate_list:
        test_results_list = []
        for cur_seed in opt.seeds:
            best_ckpt = os.path.join(f'ckpt/{dataset_name}/best_{key_eval}_{cur_seed}.pth')
            model.load_state_dict(load_checkpoint(best_ckpt))
            args['base']['seed'] = missing_seed
            args['base']['missing_rate_eval_test'] = cur_r # Set missing rate

            dataLoader = MMDataEvaluationLoader(args)
            test_results_cur_seed = evaluate(model, dataLoader, metrics)
            test_results_list.append(test_results_cur_seed)

        summary_results = summarize_metrics(test_results_list)
        print_summary_results(dataset_name, key_eval, cur_r, summary_results)


def evaluate(model, eval_loader, metrics):
    y_pred, y_true = [], []

    model.eval()
    for cur_iter, data in enumerate(eval_loader):
        incomplete_input = (data['vision_m'].to(device), data['audio_m'].to(device), data['text_m'].to(device))
        sentiment_labels = data['labels']['M'].to(device)
        
        with torch.no_grad():
            out = model((None, None, None), incomplete_input)

        y_pred.append(out['sentiment_preds'].cpu())
        y_true.append(sentiment_labels.cpu())
    
    pred, true = torch.cat(y_pred), torch.cat(y_true)
    results = metrics(pred, true)

    return results



if __name__ == '__main__':
    main()
