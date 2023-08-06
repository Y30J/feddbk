from torchvision import datasets
from torchvision.transforms import transforms
from options import args_parser
from Dataset.long_tailed_utils import train_long_tail
from Dataset.dataset import classify_label, show_clients_data_distribution, Indices2Dataset
from Dataset.sample_dirichlet import clients_indices
import numpy as np
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
from torch.utils.data.dataloader import DataLoader
from Model.Resnet8 import ResNet8

from tqdm import tqdm
import copy
import torch
import random
import wandb

class Global(object):
    def __init__(self,
                 num_classes: int,
                 device: str,
                 args):
        self.device = device
        self.num_classes = num_classes
        self.global_acc = []
        self.majority_acc = []
        self.minority_acc = []

        self.criterion = CrossEntropyLoss().to(args.device)

        self.global_model = ResNet8(resnet_size=8, scaling=4,
                                    save_activations=False, group_norm_num_groups=None,
                                    freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes).to(self.device)
        
    def initialize_for_model_fusion(self, list_dicts_local_params: list, list_nums_local_data: list):
        # fedavg
        fedavg_global_params = copy.deepcopy(list_dicts_local_params[0])
        for name_param in list_dicts_local_params[0]:
            list_values_param = []
            for dict_local_params, num_local_data in zip(list_dicts_local_params, list_nums_local_data):
                list_values_param.append(dict_local_params[name_param] * num_local_data)
            value_global_param = sum(list_values_param) / sum(list_nums_local_data)
            fedavg_global_params[name_param] = value_global_param
        return fedavg_global_params

    def global_eval(self, fedavg_params, data_test, batch_size_test):
        self.global_model.load_state_dict(fedavg_params)
        self.global_model.eval()

        # 初始化每个类别的样本数和正确预测的样本数
        class_counts = np.zeros(self.num_classes, dtype=np.int32)
        class_corrects = np.zeros(self.num_classes, dtype=np.int32)
        with torch.no_grad():
            test_loader = DataLoader(data_test, batch_size_test)
            for data_batch in test_loader:
                images, labels = data_batch
                images, labels = images.to(self.device), labels.to(self.device)
                features = self.global_model(images)
                outputs = self.global_model.classify(features)
                _, predicts = torch.max(outputs, -1)

                for i in range(labels.size(0)):
                    class_counts[labels[i]] += 1
                    if predicts[i] == labels[i]:
                        class_corrects[labels[i]] += 1

        # 计算每个类别的准确率和类均准确率
        class_acc = class_corrects / class_counts * 100
        
        global_acc = np.mean(class_acc)
        index = int(self.num_classes / 2)
        majority_acc = np.mean(class_acc[:index])
        minority_acc = np.mean(class_acc[-index:])
        self.global_acc.append(global_acc)
        self.majority_acc.append(majority_acc)
        self.minority_acc.append(minority_acc)

        # 打印结果
        print("=======================================")
        print('Class Accuracy:')
        print(class_acc)
        print('Global Accuracy:')
        print('{:.2f}'.format(global_acc))
        # print('Majority Class Accuracy:')
        # print('{:.2f}'.format(majority_acc))
        # print('Minority Class Accuracy:')
        # print('{:.2f}'.format(minority_acc))
        
        # wandb.log({"global_acc": global_acc, "majority_acc": majority_acc, "minority_acc": minority_acc})


    def download_params(self):
        return self.global_model.state_dict()


class Local(object):
    def __init__(self,
                 data_client,
                 class_list: int,
                 args):
        self.data_client = data_client

        self.device = args.device
        self.class_compose = class_list

        self.criterion = CrossEntropyLoss().to(args.device)

        self.local_model = ResNet8(resnet_size=8, scaling=4,
                                        save_activations=False, group_norm_num_groups=None,
                                        freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes).to(self.device)
        self.optimizer = SGD(self.local_model.parameters(), lr=args.lr_local_training)

    def local_train(self, args, global_params):
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip()])

        self.local_model.load_state_dict(global_params)
        self.local_model.train()
        for _ in range(args.num_epochs_local_training):
            data_loader = DataLoader(dataset=self.data_client,
                                     batch_size=args.batch_size_local_training,
                                     shuffle=True,
                                     drop_last = True)
            for data_batch in data_loader:
                images, labels = data_batch
                images, labels = images.to(self.device), labels.to(self.device)
                images = transform_train(images)
                features = self.local_model(images)
                outputs = self.local_model.classify(features)
                loss = self.criterion(outputs, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return self.local_model.state_dict()


class Local_NTD(object):
    def __init__(self,
                 data_client,
                 class_list: int,
                 args):
        self.data_client = data_client

        self.device = args.device
        self.class_compose = class_list

        self.criterion = CrossEntropyLoss().to(args.device)

        self.local_model = ResNet8(resnet_size=8, scaling=4,
                                        save_activations=False, group_norm_num_groups=None,
                                        freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes).to(args.device)
        self.optimizer = SGD(self.local_model.parameters(), lr=args.lr_local_training)

        self.tau = 1.0
        self.beta = 1.0
        self.num_classes = len(self.class_compose)
        self.KLDiv = torch.nn.KLDivLoss(reduction="batchmean")

    def local_train(self, args, global_params):
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip()])

        self.local_model.load_state_dict(global_params)
        self.local_model.train()

        global_model = copy.deepcopy(self.local_model)
        for param in global_model.parameters():
            param.requires_grad = False

        for _ in range(args.num_epochs_local_training):
            data_loader = DataLoader(dataset=self.data_client,
                                     batch_size=args.batch_size_local_training,
                                     shuffle=True)
            for data_batch in data_loader:
                images, labels = data_batch
                images, labels = images.to(self.device), labels.to(self.device)
                images = transform_train(images)
                features = self.local_model(images)
                outputs = self.local_model.classify(features)

                loss = self.criterion(outputs, labels)

                dg_features = global_model(images)
                dg_logits = global_model.classify(dg_features)
                # Add ntd loss term
                loss += self._ntd_loss(outputs, dg_logits, labels)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return self.local_model.state_dict()
    
    def _ntd_loss(self, logits, dg_logits, targets):
        """Not-tue Distillation Loss"""

        # Get smoothed local model prediction
        logits = refine_as_not_true(logits, targets, self.num_classes)
        pred_probs = torch.nn.functional.log_softmax(logits / self.tau, dim=1)

        # Get smoothed global model prediction
        with torch.no_grad():
            dg_logits = refine_as_not_true(dg_logits, targets, self.num_classes)
            dg_probs = torch.softmax(dg_logits / self.tau, dim=1)

        loss = (self.tau ** 2) * self.KLDiv(pred_probs, dg_probs)

        return loss
    
def refine_as_not_true(logits, targets, num_classes):
    nt_positions = torch.arange(0, num_classes).to(logits.device)
    nt_positions = nt_positions.repeat(logits.size(0), 1)
    nt_positions = nt_positions[nt_positions[:, :] != targets.view(-1, 1)]
    nt_positions = nt_positions.view(-1, num_classes - 1)

    logits = torch.gather(logits, 1, nt_positions)

    return logits


from torch import nn
# https://github.com/jiawei-ren/BalancedMetaSoftmax-Classification
def balanced_softmax_loss(labels, logits, sample_per_class, reduction="mean"):
    """Compute the Balanced Softmax Loss between `logits` and the ground truth `labels`.
    Args:
      labels: A int tensor of size [batch].
      logits: A float tensor of size [batch, no_of_classes].
      sample_per_class: A int tensor of size [no of classes].
      reduction: string. One of "none", "mean", "sum"
    Returns:
      loss: A float tensor. Balanced Softmax Loss.
    """
    spc = sample_per_class.type_as(logits)
    spc = spc / spc.sum()
    spc = spc.unsqueeze(0).expand(logits.shape[0], -1)
    logits = logits + spc.log()
    loss = nn.functional.cross_entropy(input=logits, target=labels, reduction=reduction)
    return loss

def kd_loss(logits, dg_logits, tau=1.0):
    """Distillation Loss"""

    # Get smoothed local model prediction
    pred_probs = nn.functional.log_softmax(logits / tau, dim=1)

    # Get smoothed global model prediction
    with torch.no_grad():
        dg_probs = torch.softmax(dg_logits / tau, dim=1)

    KLDiv = nn.KLDivLoss(reduction="batchmean")

    loss = (tau ** 2) * KLDiv(pred_probs, dg_probs)

    return loss

class Local_DBK(object):
    def __init__(self,
                 data_client,
                 class_list: int,
                 args):

        self.data_client = data_client

        self.device = args.device
        self.class_compose = class_list

        self.criterion = CrossEntropyLoss().to(args.device)
        self.mse_loss = nn.MSELoss()

        self.local_model = ResNet8(resnet_size=8, scaling=4,
                                        save_activations=False, group_norm_num_groups=None,
                                        freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes).to(self.device)
        self.optimizer = SGD(self.local_model.parameters(), lr=args.lr_local_training)

    def local_train(self, args, global_params):
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip()])

        self.local_model.load_state_dict(global_params)
        self.local_model.classifier.load_state_dict(self.local_model.classifier_b.state_dict())
        self.local_model.train()

        global_model = copy.deepcopy(self.local_model)
        for param in global_model.parameters():
            param.requires_grad = False

        for _ in range(args.num_epochs_local_training):
            data_loader = DataLoader(dataset=self.data_client,
                                     batch_size=args.batch_size_local_training,
                                     shuffle=True)
            for data_batch in data_loader:
                images, labels = data_batch
                images, labels = images.to(self.device), labels.to(self.device)
                images = transform_train(images)
                features = self.local_model(images)
                logits_b = self.local_model.classify_b(features)
                
                spc = torch.tensor(self.class_compose)
                loss_bsm = balanced_softmax_loss(labels, logits_b, spc)

                logits = self.local_model.classify(features)
                loss_ce = self.criterion(logits, labels)

                dg_features = global_model(images)
                dg_logits = global_model.classify_b(dg_features)
                logits_kd_loss = kd_loss(logits, dg_logits)

                feature_kd_loss = self.mse_loss(features, dg_features)

                args.beta = 0.5

                loss_kd = args.beta * logits_kd_loss + (1 - args.beta) * feature_kd_loss

                loss = loss_bsm# + loss_ce + loss_kd
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return self.local_model.state_dict()




def FedAvg():
    args = args_parser()
    print(
        'imb_factor:{ib}, non_iid:{non_iid}\n'
        'lr_local_training:{lr_local_training}\n'.format(
            ib=args.imb_factor,
            non_iid=args.non_iid_alpha,
            lr_local_training=args.lr_local_training,
            )
    )
    print('dataset:' + args.dataset)
    random_state = np.random.RandomState(args.seed)
    if args.dataset == 'cifar10':
        args.num_classes = 10
        # Load data
        transform_all = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2471, 0.2435, 0.2616)),
        ])
        data_local_training = datasets.CIFAR10(args.path_cifar10, train=True, download=True, transform=transform_all)
        data_global_test = datasets.CIFAR10(args.path_cifar10, train=False, transform=transform_all)

    elif args.dataset == 'cifar100':
        args.num_classes = 100
        # Load data
        transform_all = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        data_local_training = datasets.CIFAR100(args.path_cifar100, train=True, download=True, transform=transform_all)
        data_global_test = datasets.CIFAR100(args.path_cifar100, train=False, transform=transform_all)
    
    elif args.dataset == 'svhn':
        args.num_classes = 10
        # Load data
        transform_all = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
        ])
        data_local_training = datasets.SVHN(args.path_svhn, split='train', download=True, transform = transform_all)
        data_global_test = datasets.SVHN(args.path_svhn, split='test', download=True, transform = transform_all)

    # Distribute data
    list_label2indices = classify_label(data_local_training, args.num_classes)
    # heterogeneous and long_tailed setting
    _, list_label2indices_train_new = train_long_tail(copy.deepcopy(list_label2indices), args.num_classes,
                                                      args.imb_factor, args.imb_type)
    list_client2indices = clients_indices(copy.deepcopy(list_label2indices_train_new), args.num_classes,
                                          args.num_clients, args.non_iid_alpha, args.seed)
    original_dict_per_client = show_clients_data_distribution(data_local_training, list_client2indices,
                                                              args.num_classes)
    server = Global(num_classes=args.num_classes,
                          device=args.device,
                          args=args)
    total_clients = list(range(args.num_clients))
    indices2data = Indices2Dataset(data_local_training)

    global_params = torch.load('illu.pt')
    # server.global_eval(global_params, data_global_test, args.batch_size_test)

    client_index = 18
    indices2data.load(list_client2indices[client_index])
    data_client = indices2data

    # nums_data = [0 for _ in range(10)]
    # for idx in list_client2indices[client]:
    #     label = data_local_training[idx][1]
    #     nums_data[label] += 1
    # print(f'{nums_data}')

    # client = Local(data_client=data_client,
    #                             class_list=original_dict_per_client[client_index],
    #                             args=args)

    # client = Local_NTD(data_client=data_client,
    #                             class_list=original_dict_per_client[client_index],
    #                             args=args)

    client = Local_DBK(data_client=data_client,
                                class_list=original_dict_per_client[client_index],
                                args=args)
    local_params = client.local_train(args, copy.deepcopy(global_params))
    server.global_eval(local_params, data_global_test, args.batch_size_test)




    # for r in tqdm(range(1, args.num_rounds+1), desc='server-training'):
    #     global_params = server.download_params()

    #     online_clients = random_state.choice(total_clients, args.num_online_clients, replace=False)

    #     list_dicts_local_params = []
    #     list_nums_local_data = []
    #     # local training
    #     for client in online_clients:
    #         indices2data.load(list_client2indices[client])
    #         data_client = indices2data
    #         list_nums_local_data.append(len(data_client))
    #         client = Local(data_client=data_client,
    #                             class_list=original_dict_per_client[client],
    #                             args=args)
    #         # local update
    #         local_params = client.local_train(args, copy.deepcopy(global_params))
    #         list_dicts_local_params.append(copy.deepcopy(local_params))
    #     # aggregating local models with FedAvg
    #     fedavg_params = server.initialize_for_model_fusion(list_dicts_local_params, list_nums_local_data)

    #     server.global_model.load_state_dict(copy.deepcopy(fedavg_params))

    #     server.global_eval(fedavg_params, data_global_test, args.batch_size_test)
    
    # last_10_acc = server.global_acc[-10:]
    # print("Last 10 Mean ACC:{:.2f}%".format(sum(last_10_acc) / len(last_10_acc)))
    # print("Last 10 Max ACC:{:.2f}%".format(max(last_10_acc)))

    # last_majority_acc = server.majority_acc[-1]
    # print("Last Majority ACC:{:.2f}%".format(last_majority_acc))

    # last_minority_acc = server.minority_acc[-1]
    # print("Last Minority ACC:{:.2f}%".format(last_minority_acc))

    # path = 'illu.pt'
    # torch.save(server.global_model.state_dict(),path)

    print("All is Done!")




if __name__ == '__main__':
    torch.manual_seed(7)  # cpu
    torch.cuda.manual_seed(7)  # gpu
    np.random.seed(7)  # numpy
    random.seed(7)  # random and transforms
    torch.backends.cudnn.deterministic = True  # cudnn
    args = args_parser()
    # job_name = args.dataset + "_IF_" + str(args.imb_factor)
    # wandb.init(project="aaai2024", group='illu', name=job_name)
    FedAvg()


