#!/bin/bash

#SBATCH -p debug
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -J ry_stdmae_dullow
#SBATCH -t 100:00:00
#SBATCH -o %x.o%j
#SBATCH -e %x.e%j


sh /public/home/lsy/ry/STAEformer-wave-pred/model/bash.sh
