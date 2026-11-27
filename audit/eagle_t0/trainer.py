from runtime import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--arm',choices=['T-B','T-A','T-C'],required=True);p.add_argument('--seed',type=int,choices=[0,1],required=True);p.add_argument('--benchmark',action='store_true');a=p.parse_args()
train(a.arm,a.seed,a.benchmark)
