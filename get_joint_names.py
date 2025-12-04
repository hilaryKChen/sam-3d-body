#!/usr/bin/env python
# Script to extract the 127 joint names from MHR model

import torch

model_path = 'checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt'
model = torch.jit.load(model_path, map_location='cpu')
joint_names = model.get_joint_names()

print(f'Total joints: {len(joint_names)}\n')
print('Joint Names:')
print('=' * 60)
for i, name in enumerate(joint_names):
    print(f'{i:3d}: {name}')

