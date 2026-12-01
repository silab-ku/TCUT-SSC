#!/bin/bash

ckpt='pretrained/shift_4/epoch=6-val_loss=0.36393.ckpt'

for shift in 4
do
    for fold in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19
    do
        python -u train.py --max_epochs 26 --fold $fold --shift $shift --lr 1.0e-6 --resume_from_checkpoint $ckpt
    done
done
