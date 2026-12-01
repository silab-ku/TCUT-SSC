#!/bin/bash

for shift in 4
do
    for fold in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19
    do
        python -u test.py --fold $fold --shift $shift
    done
done
