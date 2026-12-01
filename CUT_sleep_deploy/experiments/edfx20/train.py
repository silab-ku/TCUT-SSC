import pathlib
import sys
from argparse import ArgumentParser

from pathlib import Path

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

sys.path.append('../../')

from sleep import fetch_dir
from module import MyModelModule

import pickle
L = 27

def main(args):
    logdir = args.exp_dir / (str(args.exp_name) + f'/shift_{args.shift}' + '/fold_' + str(args.fold))
    setattr(args, 'default_root_dir', logdir)
    setattr(args, 'exp_dir', logdir)
    fold = args.fold

    checkpoint_callback = ModelCheckpoint(
        monitor='metrics/f1',
        mode='max',
        prefix='',
        save_top_k=1,
        filepath = 'checkpoints/L'+ str(args.L) + f'/shift_{args.shift}' + '/fold_'+str(args.fold)+'/'+'{epoch}-{val_loss:.4f}',
        period=0
    )

    setattr(args, 'checkpoint_callback', checkpoint_callback)
    
    if args.mode == 'test':
        setattr(args, 'distributed_backend', None)
        setattr(args, 'replace_sampler_ddp', True)
    seed_everything(args.seed)
    model = MyModelModule(
        fold=args.fold,
        L = args.L,
        shift=args.shift,
        lr=args.lr,
        alpha=args.alpha,
        betas=args.betas,
        eps=args.eps,
        lr_step_size=args.lr_step_size,
        lr_gamma=args.lr_gamma,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        data_path=args.data_path,
        cache_dir=args.cache_dir,
        exp_dir=args.exp_dir,
        exp_name=args.exp_name,
        num_sanity_val_steps=8,
    )
    
    ########################
    # Load the pretrained model
    
    
    #########################
    ######################
    # Init Trainer
    ######################
    trainer = Trainer.from_argparse_args(args)
    
    #######################
    # Start Training
    #######################
    if args.mode == 'train':
        trainer.fit(model)
    elif args.mode == 'test':
        assert args.resume_from_checkpoint is not None
        model.freeze()
        trainer.test(model)
    else:
        raise ValueError(f'unrecognized mode {args.mode}')
    
def build_args():
    data_path = fetch_dir('data_dir', "edfx20")
    cache_dir = fetch_dir("cache_dir", "edfx20")
    logdir = fetch_dir("log_dir", must_exist=False)
    
    parent_parser = ArgumentParser(add_help=False)
    
    parser = MyModelModule.add_model_specific_args(parent_parser)
    parser = Trainer.add_argparse_args(parser)
    
    backend = 'ddp'
    
    config = dict(
        fold=0,
        L=L,
        shift=0,
        lr=1.0e-5,
        alpha=0.5,
        betas=(.9, .999),
        eps=1e-8,
        lr_step_size=40,
        lr_gamma=1.0,
        weight_decay=0.000,
        data_path=data_path,
        cache_dir=cache_dir,
        exp_dir=logdir,
        exp_name=f'edfx20/proposed2_gaussian2_pretrained/L{L}',
        batch_size=32,
        filepath='checkpoints/'
    )
    parser.set_defaults(**config)

    # trainer config
    parser.set_defaults(
        gpus=-1,
        default_root_dir=logdir,
        replace_sampler_ddp=(backend != 'ddp'),
        distributed_backend=backend,
        seed=42,
        deterministic=False,
        val_check_interval=0.1
    )
    parser.add_argument('--mode', default='train', type=str)
    args = parser.parse_args()
    
    return args

def run_cli():
    args = build_args()
    print('shift : ', args.shift)
    main(args)
    
    return args
    
if __name__ == '__main__':
    args = run_cli()