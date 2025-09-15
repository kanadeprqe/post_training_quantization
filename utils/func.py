# -*- coding:utf-8 -*-
"""
Author: Daimin Tan
Date: 19-05-2025
Description:
Version: V1.0.0
"""

from datetime import datetime

def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M")