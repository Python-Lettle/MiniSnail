'''
Author: Lettle && 1071445082@qq.com
Date: 2026-08-11 14:00:09
LastEditors: Lettle && 1071445082@qq.com
LastEditTime: 2026-12-17 15:57:06
Copyright: MIT License
Description: 
'''
import argparse
import torch
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="./output/checkpoint.pt")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint)
    
    torch.save(checkpoint["model_state_dict"], "./output/model_from_checkpoint.pt")
