'''
Author: Lettle && 1071445082@qq.com
Date: 2026-08-11 14:00:09
LastEditors: Lettle && 1071445082@qq.com
LastEditTime: 2026-12-17 15:47:25
Copyright: MIT License
Description: 
'''
from minisnail.config import SnailConfig
from transformers import AutoTokenizer, PreTrainedTokenizer

def get_tokenizer(config: SnailConfig) -> PreTrainedTokenizer:
    '''Get a tokenizer using the options in config.
    '''
    return AutoTokenizer.from_pretrained(config.tokenizer.tokenizer_root)
    
