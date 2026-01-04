# --------------------------------------------------------
# Fast R-CNN
# Copyright (c) 2015 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ross Girshick
# --------------------------------------------------------

"""Factory method for easily getting imdbs by name."""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

__sets = {}
from datasets.dior import dior
from datasets.SSDD import SSDD
from datasets.SSDD1 import SSDD1
from datasets.HRSC2016 import HRSC2016
from datasets.HRRSD import HRRSD
from datasets.HRSID import HRSID

import numpy as np

for year in ['2007']:
  for split in ['train', 'trainval', 'val', 'test']:
      name = 'dior_{}'.format(split)
      __sets[name] = (lambda split=split : dior(split, year))    
for year in ['2007']:
  for split in ['train', 'trainval', 'val', 'test']:
      name = 'SSDD_{}'.format(split)
      __sets[name] = (lambda split=split : SSDD(split, year))    
for year in ['2007']:
  for split in ['train', 'trainval', 'val', 'test']:
      name = 'SSDD1_{}'.format(split)
      __sets[name] = (lambda split=split: SSDD1(split, year))    
for year in ['2007']:
  for split in ['train', 'trainval', 'val', 'test']:
      name = 'HRSC2016_{}'.format(split)
      __sets[name] = (lambda split=split: HRSC2016(split, year))
for year in ['2007']:
  for split in ['train', 'trainval', 'val', 'test']:
      name = 'HRRSD_{}'.format(split)
      __sets[name] = (lambda split=split: HRRSD(split, year))
for year in ['2007']:
  for split in ['train', 'trainval', 'val', 'test']:
      name = 'HRSID_{}'.format(split)
      __sets[name] = (lambda split=split: HRSID(split, year))

def get_imdb(name):
  """Get an imdb (image database) by name."""
  if name not in __sets:
    raise KeyError('Unknown dataset: {}'.format(name))
  return __sets[name]()


def list_imdbs():
  """List all registered imdbs."""
  return list(__sets.keys())
