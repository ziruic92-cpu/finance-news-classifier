"""文本数据增强模块：提供同义词替换、随机删除、随机插入等增强方法。

注意：TextAugmenter 使用英文近义词词典(PPDB)，对中文文本完全无效。
当前项目中该模块暂无实际用途。
"""
from __future__ import annotations

import random
import re
from typing import List, Optional

import numpy as np


class TextAugmenter:
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)

    def substitute_synonyms(self, text: str, p: float = 0.1) -> str:
        words = text.split()
        if len(words) == 0:
            return text
        num_replace = max(1, int(len(words) * p))
        replace_indices = random.sample(range(len(words)), min(num_replace, len(words)))
        
        syn_map = {
            "good": ["great", "excellent", "nice", "fine"],
            "bad": ["poor", "terrible", "awful", "horrible"],
            "happy": ["glad", "joyful", "cheerful", "pleased"],
            "sad": ["unhappy", "sorrowful", "depressed", "melancholy"],
            "big": ["large", "huge", "enormous", "giant"],
            "small": ["little", "tiny", "minute", "petite"],
            "fast": ["quick", "rapid", "swift", "speedy"],
            "slow": ["unhurried", "leisurely", "gradual", "sluggish"],
            "important": ["significant", "crucial", "vital", "essential"],
            "interesting": ["fascinating", "intriguing", "engaging", "captivating"],
            "use": ["utilize", "employ", "apply", "utilise"],
            "make": ["create", "produce", "generate", "manufacture"],
            "get": ["obtain", "acquire", "receive", "gain"],
            "give": ["provide", "offer", "grant", "supply"],
            "take": ["accept", "receive", "seize", "obtain"],
            "say": ["state", "express", "mention", "remark"],
            "think": ["consider", "believe", "suppose", "assume"],
            "know": ["understand", "realize", "recognize", "comprehend"],
            "want": ["desire", "wish", "need", "crave"],
            "like": ["enjoy", "prefer", "admire", "fancy"],
        }
        
        for i in replace_indices:
            word = words[i].lower()
            if word in syn_map:
                words[i] = random.choice(syn_map[word])
        
        return " ".join(words)

    def random_delete(self, text: str, p: float = 0.1) -> str:
        words = text.split()
        if len(words) <= 1:
            return text
        num_delete = max(0, int(len(words) * p))
        delete_indices = random.sample(range(len(words)), min(num_delete, len(words) - 1))
        delete_indices.sort(reverse=True)
        
        for i in delete_indices:
            del words[i]
        
        return " ".join(words)

    def random_insert(self, text: str, p: float = 0.1) -> str:
        words = text.split()
        if len(words) == 0:
            return text
        
        insert_words = [
            "very", "quite", "really", "extremely",
            "some", "many", "several", "various",
            "important", "interesting", "useful", "valuable"
        ]
        
        num_insert = max(0, int(len(words) * p))
        for _ in range(num_insert):
            pos = random.randint(0, len(words))
            words.insert(pos, random.choice(insert_words))
        
        return " ".join(words)

    def random_swap(self, text: str, p: float = 0.1) -> str:
        words = text.split()
        if len(words) < 2:
            return text
        
        num_swap = max(0, int(len(words) * p))
        for _ in range(num_swap):
            i, j = random.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]
        
        return " ".join(words)

    def augment(self, text: str, aug_prob: float = 0.5) -> str:
        if random.random() > aug_prob:
            return text
        
        aug_methods = [
            self.substitute_synonyms,
            self.random_delete,
            self.random_insert,
            self.random_swap,
        ]
        
        aug_method = random.choice(aug_methods)
        return aug_method(text)

    def augment_with_strategy(self, text: str, strategy: str = "random") -> str:
        strategies = {
            "synonym": lambda: self.substitute_synonyms(text),
            "delete": lambda: self.random_delete(text),
            "insert": lambda: self.random_insert(text),
            "swap": lambda: self.random_swap(text),
            "random": lambda: self.augment(text),
            "mix": lambda: self.mix_augment(text),
        }
        
        return strategies.get(strategy, strategies["random"])()

    def mix_augment(self, text: str) -> str:
        text = self.substitute_synonyms(text, p=0.05)
        text = self.random_insert(text, p=0.05)
        text = self.random_swap(text, p=0.05)
        return text


def augment_dataset(rows: List[dict], augmenter: TextAugmenter, aug_ratio: float = 0.3) -> List[dict]:
    augmented = []
    for row in rows:
        augmented.append(row.copy())
        if random.random() < aug_ratio:
            augmented.append({
                "text": augmenter.augment(row["text"]),
                "label": row["label"],
            })
    return augmented