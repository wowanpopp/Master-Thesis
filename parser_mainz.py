"""
Functions for loading and splitting benchmark instances.
"""

import os
import random
from typing import Tuple

import pandas as pd


def split_benchmarks(dir: str, ratio: float, seed: int = 1234) -> Tuple[list[str], list[str]]:
    """
    Randomly splits benchmark files from a directory into training and validation lists.

    Args:
        dir (str): The path to the directory containing the benchmark .txt files.
        ratio (float): The proportion of files to be used for the training set.
        seed (int): Random seed for reproducible splits. Default: 1234.

    Returns:
        A tuple containing two lists of file paths: (train_files, validation_files).
    """
    benchmark_dir = dir
    # Sort before shuffle for OS-independent ordering
    all_files = sorted([dir + "/" + f for f in os.listdir(benchmark_dir) if f.endswith('.txt')])

    rng = random.Random(seed)
    rng.shuffle(all_files)
    split_index = int(ratio * len(all_files))
    train_files = all_files[:split_index]
    valid_files = all_files[split_index:]
    return train_files, valid_files


def parse_benchmark_instance(path: str) -> pd.DataFrame:
    """
    Parses a single benchmark file and returns its content as a pandas DataFrame.

    Args:
        path (str): The full path to a single benchmark instance file.

    Returns:
        pd.DataFrame: A DataFrame containing the parsed data for the instance.
    """
    
    with open(path, 'r', encoding='utf-8', errors='replace') as file:
        lines = file.readlines()

    data = {}
    current_section = None

    sku_list = []
    order_list = []

    for line in lines:
        
        line = line.strip()
        if not line:
            continue

        if line.startswith("NUM_SKUS"):
            current_section = "SKU"
            continue
        elif line.startswith("ORDER_SECTION"):
            current_section = "ORDER"
            continue
        elif line.startswith("EOF"):
            break

        parts = line.split()

        if current_section is None:
            if line.startswith("COMMENT"):
                # Extract OPTIMAL_LENGTH robustly from 'COMMENT : <value>'
                for part in reversed(parts):
                    try:
                        data['OPTIMAL_LENGTH'] = str(int(part))
                        break
                    except ValueError:
                        continue
            elif line.startswith('NUM_AISLES') or \
                line.startswith('NUM_CELLS') or \
                line.startswith('DISTANCE_AISLE_TO_AISLE') or \
                line.startswith('DISTANCE_CELL_TO_CELL'):
                key = parts[0]
                value = ' '.join(parts[2:])
                data[key] = value

        elif current_section == "SKU":
            if parts[0] == 'ID':
                sku_dict = {
                    'ID': int(parts[1]),
                    'AISLE': int(parts[3]),
                    'CELL': int(parts[5]),
                }
                sku_list.append(sku_dict)

        elif current_section == "ORDER":
            if parts[0] == 'ID':
                order_list.append(int(parts[1]))

    data['SKU_SECTION'] = sku_list
    data['ORDER_SECTION'] = order_list

    df = pd.DataFrame([data])
    return df