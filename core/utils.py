import os
import torch
import numpy as np
import random


def save_model(save_path, epoch, model, optimizer=None, save_optimizer=True):
    states = {
        'epoch': epoch + 1,
        'state_dict': model.state_dict(),
    }
    if save_optimizer and optimizer is not None:
        states['optimizer'] = optimizer.state_dict()
    torch.save(states, save_path)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def _should_save(save_best_model, save_best_key, key_eval):
    return save_best_model and (save_best_key == '' or save_best_key == key_eval)


def get_best_results(
        results, best_results, epoch, model, optimizer, ckpt_root, seed, save_best_model,
        save_best_key='', save_optimizer=True):
    if epoch == 1:
        for key, value in results.items():
            best_results[key] = value
        if save_best_model and save_best_key != '' and save_best_key in results:
            ckpt_path = os.path.join(ckpt_root, f'best_{save_best_key}_{seed}.pth')
            save_model(ckpt_path, epoch, model, optimizer, save_optimizer=save_optimizer)
    else:
        for key, value in results.items():
            if (key == 'Has0_acc_2') and (value > best_results[key]):
                best_results[key] = value
                best_results['Has0_F1_score'] = results['Has0_F1_score']

                if _should_save(save_best_model, save_best_key, 'Has0_acc_2'):
                    key_eval = 'Has0_acc_2'
                    ckpt_path = os.path.join(ckpt_root, f'best_{key_eval}_{seed}.pth')
                    save_model(ckpt_path, epoch, model, optimizer, save_optimizer=save_optimizer)
            
            elif (key == 'Non0_acc_2') and (value > best_results[key]):
                best_results[key] = value
                best_results['Non0_F1_score'] = results['Non0_F1_score']

                if _should_save(save_best_model, save_best_key, 'Non0_acc_2'):
                    key_eval = 'Non0_acc_2'
                    ckpt_path = os.path.join(ckpt_root, f'best_{key_eval}_{seed}.pth')
                    save_model(ckpt_path, epoch, model, optimizer, save_optimizer=save_optimizer)
            
            elif key == 'MAE' and value < best_results[key]:
                best_results[key] = value
                # best_results['Corr'] = results['Corr']

                if _should_save(save_best_model, save_best_key, 'MAE'):
                    key_eval = 'MAE'
                    ckpt_path = os.path.join(ckpt_root, f'best_{key_eval}_{seed}.pth')
                    save_model(ckpt_path, epoch, model, optimizer, save_optimizer=save_optimizer)

            elif key == 'Mult_acc_2' and (value > best_results[key]):
                best_results[key] = value
                best_results['F1_score'] = results['F1_score']

                if _should_save(save_best_model, save_best_key, 'Mult_acc_2'):
                    key_eval = 'Mult_acc_2'
                    ckpt_path = os.path.join(ckpt_root, f'best_{key_eval}_{seed}.pth')
                    save_model(ckpt_path, epoch, model, optimizer, save_optimizer=save_optimizer)

            elif key == 'Mult_acc_3' or key == 'Mult_acc_5' or key == 'Mult_acc_7' or key == 'Corr':
                if value > best_results[key]:
                    best_results[key] = value

                    if _should_save(save_best_model, save_best_key, key):
                        key_eval = key
                        ckpt_path = os.path.join(ckpt_root, f'best_{key_eval}_{seed}.pth')
                        save_model(ckpt_path, epoch, model, optimizer, save_optimizer=save_optimizer)
            
            else:
                pass
    
    return best_results
