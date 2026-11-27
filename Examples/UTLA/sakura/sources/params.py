"""Params for ADDA."""
labeling_method = 'identity' # labeling of trace
batch_size = 50
total_epoch = 200
finetune_epoch = 20 # epoch number for fine-tuning
lr = 0.001 # learning rate
log_interval = 50 # epoch interval to log training information
train_num = 85000
valid_num = 5000
source_test_num = 9900
target_test_num = 9900
trace_offset = 0
trace_length = 1000

train_num_fix = 85000
target_finetune_num = 85000

lambda1 = 0.05
lambda2 = 2

# params for optimizing models
d_learning_rate = 1e-5
c_learning_rate = 1e-3
beta1 = 0.5
beta2 = 0.9
