#!/usr/bin/env python
# coding: utf-8

from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torch
from torch import optim
from torch.autograd import Variable
import numpy as np
import os
import math
from scipy.stats import norm
from torch import nn
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt  
from sklearn import preprocessing
import itertools
import random
import sys
import params

# main
set_UTLA_train= int(sys.argv[1])
source_device= int(sys.argv[2]) 
target_device= int(sys.argv[3]) 

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def make_variable(tensor, volatile=False):
    """Convert Tensor to Variable."""
    if torch.cuda.is_available():
        tensor = tensor.cuda()
    return tensor

### handle the dataset
class TorchDataset(Dataset):
    def __init__(self, trs_file, label_file, trace_num, trace_offset, trace_length):
        self.trs_file = trs_file
        self.label_file = label_file
        self.trace_num = trace_num
        self.trace_offset = trace_offset
        self.trace_length = trace_length
        self.ToTensor = transforms.ToTensor()
    def __getitem__(self, i):
        index = i % self.trace_num
        trace = self.trs_file[index,:]
        label = self.label_file[index]
        trace = trace[self.trace_offset:self.trace_offset+self.trace_length]
        trace = np.reshape(trace,(1,-1))
        trace = self.ToTensor(trace)
        trace = np.reshape(trace, (1,-1))
        label = torch.tensor(label, dtype=torch.long) 
        return trace.float(), label
    def __len__(self):
        return self.trace_num
    
### data loader for training
def load_training(batch_size, kwargs):
    data = TorchDataset(**kwargs)
    train_loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=1, pin_memory=True)
    return train_loader

### data loader for testing
def load_testing(batch_size, kwargs):
    data = TorchDataset(**kwargs)
    test_loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False, drop_last=True, num_workers=1, pin_memory=True)
    return test_loader


InvSbox = [82, 9, 106, 213, 48, 54, 165, 56, 191, 64, 163, 158, 129, 243, 215, 251, 124, 227, 57, 130, 155, 47, 255, 135,
           52, 142, 67, 68, 196, 222, 233, 203, 84, 123, 148, 50, 166, 194, 35, 61,238, 76, 149, 11, 66, 250, 195, 78, 8,
           46, 161, 102, 40, 217, 36, 178, 118, 91, 162, 73, 109, 139, 209, 37, 114, 248, 246, 100, 134, 104, 152, 22, 212,
           164, 92, 204, 93, 101, 182, 146, 108, 112, 72, 80, 253, 237, 185, 218, 94, 21, 70, 87, 167, 141, 157, 132, 144,
           216, 171, 0, 140, 188, 211, 10, 247, 228, 88, 5, 184, 179, 69, 6, 208, 44, 30, 143, 202, 63, 15, 2, 193, 175, 189,
           3, 1, 19, 138, 107, 58, 145, 17, 65, 79, 103, 220, 234, 151, 242, 207, 206, 240, 180, 230, 115, 150, 172, 116, 34,
           231, 173, 53, 133, 226, 249, 55, 232, 28, 117, 223, 110, 71, 241, 26, 113, 29, 41, 197, 137, 111, 183, 98, 14, 170,
           24,190, 27, 252, 86, 62, 75, 198, 210, 121, 32, 154, 219, 192, 254, 120, 205, 90, 244, 31, 221, 168, 51, 136, 7,
           199, 49, 177, 18, 16, 89, 39, 128, 236, 95, 96, 81, 127, 169, 25, 181,74, 13, 45, 229, 122, 159, 147, 201, 156,
           239, 160, 224, 59, 77, 174, 42, 245, 176, 200, 235, 187, 60, 131, 83, 153, 97, 23, 43, 4, 126, 186, 119, 214, 38,
           225, 105, 20, 99, 85, 33,12, 125]
           
### test/attack
def test(model, profile_model, device_id, model_flag='pretrained'):
    """
    - model : the current model 
    - device_id : id of the tested device
    - disp_GE : whether to attack/calculate guessing entropy (GE)
    - model_flag : a string for naming GE result
    """
    # enter evaluation mode
    model.eval()
    test_loss = 0
    # the number of correct prediction
    correct = 0
    test_loss = 0 
    mmd_loss = 0
    encoder_loss = 0
    clf_criterion = nn.CrossEntropyLoss()
    test_num = params.target_test_num
    test_loader = target_test_loader
    real_key = real_key_02
    test_preds_all = torch.zeros((test_num, class_num), dtype=torch.float, device='cpu')
    iter_target = iter(target_test_loader)
    iter_source = iter(source_test_loader)
    iter_num = len(target_test_loader)
    for i in range(0,iter_num):
        source_data, _  = next(iter_source)
        target_data, target_label = next(iter_target)
        if cuda:
            source_data = source_data.cuda()
            target_data = target_data.cuda()
            target_label = target_label.cuda()
        target_data = Variable(target_data)
        source_data = Variable(source_data)
        target_label = Variable(target_label)
        target_preds, target_feat, target_featm1 = model(target_data)
        _, source_feat, source_featm1 = profile_model(source_data)
        test_preds_all[i*params.batch_size:(i+1)*params.batch_size, :] = target_preds
        test_loss += clf_criterion(target_preds, target_label)

        mmd_loss1 = mmd_rbf(source_feat, target_feat)  # MMD loss between source and target features
        mmd_loss2 = mmd_rbf(source_featm1, target_featm1) # MMD loss between previous features (for stability)

        mmd_loss += params.lambda1*mmd_loss1 + params.lambda2*mmd_loss2
        encoder_loss += clf_criterion(target_feat, Variable((torch.ones(target_feat.size(0)).long()).cuda()))
        pred = target_preds.data.max(1)[1]
        correct += pred.eq(target_label.data.view_as(pred)).cpu().sum()

    test_loss /= len(test_loader)
    mmd_loss /= len(test_loader)
    encoder_loss /= len(test_loader)
    print('Target test loss: {:.4f}, Target test accuracy: {}/{} ({:.2f}%), MMD loss: {:.4f}, Encoder Loss: {:.4f}\n'.format(
        test_loss.data, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset), mmd_loss.data, encoder_loss.data))
    plot_guessing_entropy(test_preds_all.numpy(), real_key, device_id, model_flag)

### UTLA
def UTLA_train(epoch, atn_target, atn_profile, critic):
    """
    - epoch : the current epoch
    - atn_target: the adversarial transfer network for the target device
    - atn_profile: the adversarial transfer network for the profiling device
    - critic: the Discriminator
    """
    
    # enter training mode
    atn_target.train()
    critic.train()
    atn_profile.eval()
    # get the number of batches
    clf_criterion = nn.CrossEntropyLoss()
    # train on each batch of data
    #for i in range(1, num_iter_source+1):
    data_zip = enumerate(zip(source_train_loader, target_finetune_loader))
    for step, ((images_src, _), (images_tgt, _)) in data_zip:
        # get traces and labels for source domain
        source_data = make_variable(images_src)
        target_data = make_variable(images_tgt)
        ############################
        ### Train  Discriminator ###
        ############################
        optimizer_critic.zero_grad()

        # extract and concat features
        _,feat_s,_ = atn_profile(source_data)
        _,feat_t,_ = atn_target(target_data)
        feat_concat = torch.cat((feat_s, feat_t), 0)

        # predict on discriminator
        pred_concat = critic(feat_concat.detach())

        # prepare domain labels, 1 for source device, 0 for target device
        critic_label_s = make_variable((torch.ones(feat_s.size(0)).long()).cuda())
        critic_label_t = make_variable((torch.zeros(feat_t.size(0)).long()).cuda())
        critic_label_concat = torch.cat((critic_label_s, critic_label_t), 0)
        
        # compute loss for critic
        loss_critic = clf_criterion(pred_concat, critic_label_concat)
        loss_critic.backward()

        # optimize critic
        optimizer_critic.step()

        preds_disc_train = pred_concat.data.max(1, keepdim=True)[1]
        # get the number of correct prediction
        correct_batch_disc_train = preds_disc_train.eq(critic_label_concat.data.view_as(preds_disc_train)).float().mean()

        #breakpoint()
        if step % params.log_interval == 0:
            print('Epoch Encoder {}: [{}/{} ({:.0f}%)]\tcritic_loss: {:.2f}\tencoder_loss: NA,\tcritic_acc: {:.2f}'.format(
                epoch, step * len(source_data), len(source_train_loader) * params.batch_size, 100. * step / len(source_train_loader), loss_critic.data, correct_batch_disc_train * 100))
        
        ############################
        ### Train   the  Encoder ###
        ############################
        # zero gradients for optimizer
        optimizer_model.zero_grad()

        # extract target features
        _,feat_s,feat_sm1 = atn_profile(source_data)
        _,feat_t,feat_tm1 = atn_target(target_data)

        # predict on discriminator
        pred_t_enctrain = critic(feat_t.detach())

        # prepare fake labels
        fake_label_t = make_variable((torch.ones(pred_t_enctrain.size(0)).long()).cuda())

        # compute adversarial discriminator loss 
        loss_tgt = clf_criterion(pred_t_enctrain, fake_label_t)

        # compute mmd-loss
        mmd_loss1 = mmd_rbf(feat_s,feat_t)
        mmd_loss2 = mmd_rbf(feat_sm1,feat_tm1)

        # compute classification loss on source data
        loss_mmd = params.lambda1*mmd_loss1 + params.lambda2*mmd_loss2

        total_loss = loss_tgt + loss_mmd
        
        #total_loss.backward()
        total_loss.backward()

        # optimize total loss
        optimizer_model.step()

        # predict on discriminator
        _,feat_t_enctrain,_ = atn_target(target_data)
        feat_concat_enctrain = torch.cat((feat_s, feat_t_enctrain), 0)
        pred_concat_enctrain = critic(feat_concat_enctrain.detach())
        loss_critic_enctrain = clf_criterion(pred_concat_enctrain, critic_label_concat)
        preds_encoder = pred_concat_enctrain.data.max(1, keepdim=True)[1]
        
        # get the number of correct prediction
        correct_batch_encoder = preds_encoder.eq(critic_label_concat.data.view_as(preds_encoder)).float().mean()
        #breakpoint()
        if step % params.log_interval == 0:
            #print(torch.eq(preds_encoder,preds_disc_train).all())
            print('Epoch Encoder {}: [{}/{} ({:.0f}%)]\tcritic_loss: {:.2f}\tencoder_loss: {:.2f}\tcritic_acc: {:.2f}'.format(
                epoch, step * len(source_data), len(source_train_loader) * params.batch_size, 100. * step / len(source_train_loader), loss_critic_enctrain.data,
                loss_tgt.data, correct_batch_encoder * 100))
            
### show the guessing entropy 
def plot_guessing_entropy(preds, real_key, device_id, model_flag):
    """
    - preds : the probability for each class (n*256 for a byte)
    - real_key : the key of the target device
    - device_id : id of the target device
    - model_flag : a string for naming GE result
    """
    # max trace num for attack
    trace_num_max = 5000
    guessing_entropy = np.zeros(trace_num_max)
    mean_est = np.zeros([256])
    var_est = np.zeros([256])
    score_mat = np.zeros((trace_num_max, 256))
    if device_id == target_device_id: # attack on the target domain
        ciphertext = ciphertexts_target
    elif device_id == source_device_id: # attack on the source domain
        ciphertext = ciphertexts_source
    for i in range(0,trace_num_max):
        temp_real = int(ciphertext[i, 1]) ^ real_key
        initialState2 = InvSbox[temp_real]
        truelabel = initialState2 ^ int(ciphertext[i, 5])
        for key_guess in range(0, 256):
            temp = int(ciphertext[i, 1]) ^ key_guess
            initialState1 = InvSbox[temp]
            label = initialState1 ^ int(ciphertext[i, 5])
            score_mat[i, key_guess] = preds[i, label] - preds[i, truelabel]
    
    for key_guess in range(0, 256):
        mean_est[key_guess] = np.mean(score_mat[:,key_guess])
        var_est[key_guess] = np.var(score_mat[:,key_guess])
    #breakpoint()
    # attack multiples times for average
    for i in range(0,trace_num_max):
        guessing_entropy[i] = 1
        for fk in range(0, 256):
            if(fk!=real_key):
                guessing_entropy[i] = guessing_entropy[i]  + norm.cdf(np.sqrt(i+1)*mean_est[fk]/np.sqrt(var_est[fk]), loc=0, scale=1)
    #breakpoint()
    guessing_entropy = guessing_entropy.astype(int)
    if(np.size(np.where(guessing_entropy<2))==0):
        output_str = np.argmin(guessing_entropy)
    else:
        # find the first point where GE < 2
        output_str = np.where(guessing_entropy<2)[0][0]
    #breakpoint()
    print(output_str+1, guessing_entropy[-1])
    plt.figure(figsize=(6,4))
    p1, = plt.plot(guessing_entropy,color='red')
    plt.xlabel('Number of traces')
    plt.ylabel('Guessing entropy')
    plt.ylim((0, 128))
    plt.show()
    plt.savefig('./figures/GE_UTLA_'+ labeling_method + '_{}_to_{}_'.format(source_device_id, device_id) + model_flag + '.png') 
    np.save('./results/GE_UTLA_'+ labeling_method + '_{}_to_{}_'.format(source_device_id, device_id) + model_flag, guessing_entropy)

### kernel function
def guassian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    - source : source data
    - target : target data
    - kernel_mul : multiplicative step of bandwidth (sigma)
    - kernel_num : the number of guassian kernels
    - fix_sigma : use a fix value of bandwidth
    """
    n_samples = int(source.size()[0])+int(target.size()[0])
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(int(total.size(0)), \
                                       int(total.size(0)), \
                                       int(total.size(1)))
    total1 = total.unsqueeze(1).expand(int(total.size(0)), \
                                       int(total.size(0)), \
                                       int(total.size(1)))
    # |x-y|
    L2_distance = ((total0-total1)**2).sum(2) 
    
    # bandwidth
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
    # take the current bandwidth as the median value, and get a list of bandwidths (for example, when bandwidth is 1, we get [0.25,0.5,1,2,4]). 
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]

    # exp(-|x-y|/bandwidth)
    kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for \
                  bandwidth_temp in bandwidth_list]

    # return the final kernel matrix
    return sum(kernel_val)

### MMD loss function based on guassian kernels
def mmd_rbf(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    - source : source data
    - target : target data
    - kernel_mul : multiplicative step of bandwidth (sigma)
    - kernel_num : the number of guassian kernels
    - fix_sigma : use a fix value of bandwidth
    """
    loss = 0.0
    batch_mmd_size = int(source.size()[0])
    kernels = guassian_kernel(source, target,kernel_mul=kernel_mul,kernel_num=kernel_num, fix_sigma=fix_sigma)
    XX = kernels[:batch_mmd_size, :batch_mmd_size] # Source<->Source
    YY = kernels[batch_mmd_size:, batch_mmd_size:] # Target<->Target
    XY = kernels[:batch_mmd_size, batch_mmd_size:] # Source<->Target
    YX = kernels[batch_mmd_size:, :batch_mmd_size] # Target<->Source
    loss = torch.mean(XX + YY - XY -YX)
    return loss

source_device_id = source_device
target_device_id = target_device

if(source_device==1):
    real_key_01 = 0x21 # key of the source domain
elif(source_device==2):
    real_key_01 = 0xCD # key of the source domain
elif(source_device==3):
    real_key_01 = 0x8F # key of the source domain

if(target_device==1):
    real_key_02 = 0x21 # key of the target domain
elif(target_device==2):
    real_key_02 = 0xCD # key of the target domain
elif(target_device==3):
    real_key_02 = 0x8F # key of the target domain

batch_size = 50
total_epoch = 100
finetune_epoch = 20 # epoch number for fine-tuning
lr = 0.001 # learning rate
log_interval = 50 # epoch interval to log training information
train_num = 85000
valid_num = 5000
source_test_num = 9900
target_test_num = 9900
trace_offset = 0
trace_length = 1000
source_file_path = '../Cross-Device-Profiled-Attack/Different_Devices/SAKURA_AES/Data/device'+str(source_device)+'/'
target_file_path = '../Cross-Device-Profiled-Attack/Different_Devices/SAKURA_AES/Data/device'+str(target_device)+'/'

no_cuda =False
cuda = not no_cuda and torch.cuda.is_available()
seed = 42
torch.manual_seed(seed)
if cuda:
    torch.cuda.manual_seed(seed)

class_num = 256
labeling_method = 'identity' # labeling of trace
train_num_fix = 85000
target_finetune_num = 85000
trace_num_max = 5000
# to load traces and labels
X_train_source = np.load(source_file_path + 'X_train.npy')
Y_train_source = np.load(source_file_path + 'Y_train.npy')
X_attack_source = np.load(source_file_path + 'X_attack.npy')
Y_attack_source = np.load(source_file_path + 'Y_attack.npy')
X_train_target = np.load(target_file_path + 'X_train.npy')
Y_train_target = np.load(target_file_path + 'Y_train.npy')
X_attack_target = np.load(target_file_path + 'X_attack.npy')
Y_attack_target = np.load(target_file_path + 'Y_attack.npy')

# to load ciphertexts
ciphertexts_source = np.load(source_file_path + 'ciphertexts_attack.npy')
ciphertexts_target = np.load(target_file_path + 'ciphertexts_attack.npy')

#breakpoint()

mn = np.repeat(np.mean(X_train_source, axis=1, keepdims=True), X_train_source.shape[1], axis=1)
std = np.repeat(np.std(X_train_source, axis=1, keepdims=True), X_train_source.shape[1], axis=1)
X_train_source = (X_train_source - mn)/std

mn = np.repeat(np.mean(X_attack_source, axis=1, keepdims=True), X_attack_source.shape[1], axis=1)
std = np.repeat(np.std(X_attack_source, axis=1, keepdims=True), X_attack_source.shape[1], axis=1)
X_attack_source = (X_attack_source - mn)/std

mn = np.repeat(np.mean(X_train_target, axis=1, keepdims=True), X_train_source.shape[1], axis=1)
std = np.repeat(np.std(X_train_target, axis=1, keepdims=True), X_train_source.shape[1], axis=1)
X_train_target = (X_train_target - mn)/std

mn = np.repeat(np.mean(X_attack_target, axis=1, keepdims=True), X_attack_target.shape[1], axis=1)
std = np.repeat(np.std(X_attack_target, axis=1, keepdims=True), X_attack_target.shape[1], axis=1)
X_attack_target = (X_attack_target - mn)/std

# parameters of data loader
# parameters of data loader
kwargs_source_train = {
        'trs_file': X_train_source[0:train_num,:],
        'label_file': Y_train_source[0:train_num],
        'trace_num':train_num,
        'trace_offset':trace_offset,
        'trace_length':trace_length,
}
kwargs_source_valid = {
        'trs_file': X_train_source[train_num:train_num+valid_num,:],
        'label_file': Y_train_source[train_num:train_num+valid_num],
        'trace_num':valid_num,
        'trace_offset':trace_offset,
        'trace_length':trace_length,
}
kwargs_source_test = {
        'trs_file': X_attack_source,
        'label_file': Y_attack_source,
        'trace_num':source_test_num,
        'trace_offset':trace_offset,
        'trace_length':trace_length,
}
kwargs_target_finetune = {
        'trs_file': X_train_target[0:target_finetune_num,:],
        'label_file': Y_train_target[0:target_finetune_num],
        'trace_num':target_finetune_num,
        'trace_offset':trace_offset,
        'trace_length':trace_length,
}
kwargs_target = {
        'trs_file': X_attack_target,
        'label_file': Y_attack_target,
        'trace_num':target_test_num,
        'trace_offset':trace_offset,
        'trace_length':trace_length,
}
source_train_loader = load_training(batch_size, kwargs_source_train)
source_valid_loader = load_training(batch_size, kwargs_source_valid)
source_test_loader = load_testing(batch_size, kwargs_source_test)
target_finetune_loader = load_training(batch_size, kwargs_target_finetune)
target_test_loader = load_testing(batch_size, kwargs_target)
print('Load data complete!')

### the fine-tuning model
class UTLA_Net(nn.Module):
    def __init__(self, num_classes=class_num):
        super(UTLA_Net, self).__init__()
        # the encoder part
        self.features_1 = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=1),
            nn.SELU(),
            nn.BatchNorm1d(8),
            nn.AvgPool1d(kernel_size=2, stride=2))
        self.features_2 = nn.Sequential(    
            nn.Conv1d(8, 16, kernel_size=11),
            nn.SELU(),
            nn.BatchNorm1d(16),
            nn.AvgPool1d(kernel_size=11, stride=11))
        self.features_3 = nn.Sequential(  
            nn.Conv1d(16, 32, kernel_size=2),
            nn.SELU(),
            nn.BatchNorm1d(32),
            nn.AvgPool1d(kernel_size=3, stride=3),
        )
        self.features_4 = nn.Sequential(  
            nn.Conv1d(32, 64, kernel_size=3),
            nn.SELU(),
            nn.BatchNorm1d(64),
            nn.AvgPool1d(kernel_size=4, stride=4),
            nn.Flatten()
        )
        # the fully-connected layer 1
        self.classifier_1 = nn.Sequential(
            nn.Linear(192, 2),
            nn.SELU(),
        )
        # the output layer
        self.final_classifier = nn.Sequential(
            nn.Linear(2, num_classes)
        )
    # how the network runs
    def forward(self, target):
        #target data flow
        target = self.features_1(target)
        target_0 = self.features_2(target)
        target_1 = self.features_3(target_0)
        target_2 = self.features_4(target_1)
        target_2 = target_2.view(target_2.size(0), -1)
        target_3 = self.classifier_1(target_2)
        result = self.final_classifier(target_3)
        return result, target_2, target_1.view(target_1.size(0), -1)
    

# Randomly re-initialize features_1, features_2, features_3
def weights_init_random(m):
    if isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(m.weight, nonlinearity='selu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity='selu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

### the discriminator
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        # the discriminator
        self.discriminator = nn.Sequential(
            nn.Linear(192, 64),
            nn.SELU(),
            nn.Linear(64, 2)
        )
    # how the network runs
    def forward(self, input):
        output = self.discriminator(input)
        return output

# create a target network
UTLA_training_model = UTLA_Net(num_classes=class_num)
UTLA_profile_model = UTLA_Net(num_classes=class_num)
discriminator = Discriminator()

if cuda:
    UTLA_training_model.cuda()
    UTLA_profile_model.cuda()
    discriminator.cuda()

# initialize a big enough loss
min_loss = 1000
Intermediate_GE = np.zeros([params.finetune_epoch])
Intermediate_NTGE = np.zeros([params.finetune_epoch])

optimizer_critic = optim.SGD([
        {'params': discriminator.discriminator.parameters()},
    ],lr=params.d_learning_rate, weight_decay=0.0005, momentum=0.9)
optimizer_model = optim.SGD([
        {'params': UTLA_training_model.features_1.parameters()},
        {'params': UTLA_training_model.features_2.parameters()},
        {'params': UTLA_training_model.features_3.parameters()},
        {'params': UTLA_training_model.features_4.parameters()}
    ],lr=params.c_learning_rate, weight_decay=0.0005, momentum=0.9)

# load the pre-trained network
if(set_UTLA_train==1):
    print("Start-training")
    #initialization-profile
    checkpoint_profile = torch.load('./models/pre-trained_device{}.pth'.format(source_device_id),weights_only=True)
    model_dict = checkpoint_profile['model_state_dict']
    UTLA_profile_model.load_state_dict(model_dict)
    #initialization-target
    #checkpoint_target = torch.load('./models/pre-trained_device_{}_{}.pth'.format(source_device_id, target_device_id),weights_only=True)
    checkpoint_target = torch.load('./models/pre-trained_device{}.pth'.format(source_device_id),weights_only=True)
    model_dict = checkpoint_target['model_state_dict']
    UTLA_training_model.load_state_dict(model_dict)
    #UTLA_training_model.features_1.apply(weights_init_random)
    #UTLA_training_model.features_2.apply(weights_init_random)
    #UTLA_training_model.features_3.apply(weights_init_random)

    # restore the optimizer state
    for epoch in range(1, params.finetune_epoch + 1):
        print(f'Train Epoch {epoch}:')
        if(epoch>15):
            optimizer_critic = optim.SGD([
                {'params': discriminator.discriminator.parameters()},
                 ],lr=params.d_learning_rate/10, weight_decay=0.0005, momentum=0.9)
            optimizer_model = optim.SGD([
                {'params': UTLA_training_model.features_1.parameters()},
                {'params': UTLA_training_model.features_2.parameters()},
                {'params': UTLA_training_model.features_3.parameters()},
                {'params': UTLA_training_model.features_4.parameters()}
            ],lr=params.c_learning_rate/10, weight_decay=0.0005, momentum=0.9)
        UTLA_train(epoch, UTLA_training_model, UTLA_profile_model, discriminator)
        torch.save({
        'epoch': epoch,
        'model_state_dict': UTLA_training_model.state_dict(),
        }, './models/UTLA-final_device{}_to_{}.pth'.format(source_device_id, target_device_id))

# create a network
UTLA_test_model = UTLA_Net(num_classes=class_num)
print('Construct model complete')
if cuda:
    UTLA_test_model.cuda()
# load the final network
if(target_device_id==source_device_id):
    checkpoint = torch.load('./models/pre-trained_device{}.pth'.format(source_device_id),weights_only=True)
else:
    checkpoint = torch.load('./models/UTLA-final_device{}_to_{}.pth'.format(source_device_id, target_device_id),weights_only=True)

model_dict = checkpoint['model_state_dict']
UTLA_test_model.load_state_dict(model_dict)

# evaluate the final model on source and target domain
with torch.no_grad():
    print('Result on target device:')
    test(UTLA_test_model, UTLA_profile_model, target_device_id, model_flag='UTLA_target')

