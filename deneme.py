import pandas as pd
import numpy as np
import random
from math import radians, sin, cos, sqrt, atan2

# Veri oku
file = pd.read_csv(r"durak-listesi-ve-koordinatlar.csv",encoding="utf-16",sep="\t")
file = file.apply(pd.to_numeric, errors='ignore')
print(file)