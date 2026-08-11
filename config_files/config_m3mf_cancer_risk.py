import os
from pathlib import Path
# model configs

modalities = 'img,txt,task'
model = 'm3fm_large'
multi_task_head = "v2"

embed_dim = 1024

head_dim_dict = {
    'cancer_risk': 1024,
}

task_dim_dict = {
    'cancer_risk': 7,
}

num_head_dict = {
    'cancer_risk': 1,
}

task_head_map_dict = {
    'cancer_risk': 'cancer_risk',
}

loss_weight_dict = {
    'cancer_risk': [1.0, 1.0],
}

task_base_dict = {
    'cancer_risk': -1.0,
}

gpu = 0
crop_size = [128, 448, 320]
cube_size = [16, 16, 16]
hu_range = [-1300, 150]
data_name = ['cancer_risk']
task_id = 15


demo_data_dir = Path(os.environ.get('M3FM_DEMO_DATA_DIR', 'demo_data'))
model_weight = str(demo_data_dir / 'model_cancer_risk.pth')
