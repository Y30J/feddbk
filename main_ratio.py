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


# https://github.com/balanced-fl/Addressing-Class-Imbalance-FL/tree/master/FEMNIST-monitor

def ratio_loss_data(label, num_classes):
    dict_users = {i: np.array([], dtype='int64') for i in range(num_classes)}
    for class_index in range(num_classes):
        idx_temp = label[class_index]
        dict_users[class_index] = np.concatenate((dict_users[class_index], idx_temp[0:63]), axis=0)
    return dict_users


def outlier_detect(w_global, w_local, itera):
    w_global = w_global['classifier.weight'].cpu().numpy()
    w = []
    for i in range(len(w_local)):
        temp = (w_local[i]['classifier.weight'].cpu().numpy() - w_global) * 100
        w.append(temp)
    res = search_neuron_new(w)
    return res

def search_neuron_new(w):
    w = np.array(w)
    pos_res = np.zeros((len(w), 100, 512))
    for i in range(w.shape[1]):
        for j in range(w.shape[2]):
            temp = []
            for p in range(len(w)):
                temp.append(w[p, i, j])
            max_index = temp.index(max(temp))
            # pos_res[max_index, i, j] = 1 
            
            if w[max_index, i, j] == 0:
                outlier = np.where(temp == w[max_index, i, j])
            else:
                outlier = np.where(np.abs(temp) / abs(w[max_index, i, j]) > 0.80)
            if len(outlier[0]) < 2:
                pos_res[max_index, i, j] = 1
            # pos_res[max_index, i, j] = 1
    return pos_res

def whole_determination(pos, w_glob_last, cc_net, num_classes):
    ratio_res = []
    for it in range(num_classes):
        cc_class = it
        aux_sum = 0
        aux_other_sum = 0
        # layer = 0
        # print(pos.shape[1])
        # print(pos.shape[2])
        for i in range(pos.shape[1]):
            for j in range(pos.shape[2]):
                if pos[cc_class, i, j] == 1:
                    temp = []
                    last = w_glob_last['classifier.weight'].cpu().numpy()[i, j]
                    cc = cc_net[cc_class]['classifier.weight'].cpu().numpy()[i, j]
                    for p in range(len(cc_net)):
                        temp.append(cc_net[p]['classifier.weight'].cpu().numpy()[i, j] - last)
                    temp = np.array(temp)
                    temp = np.delete(temp, cc_class)
                    temp_ave = np.sum(temp) / (len(cc_net) - 1)
                    aux_sum += cc - last
                    aux_other_sum += temp_ave
        if aux_other_sum != 0:
            res = abs(aux_sum) / abs(aux_other_sum)
        else:
            res = 10
        # print('label {}-----aux_data:{}, aux_other:{}, ratio:{}'.format(it, aux_sum, aux_other_sum, res))
        ratio_res.append(res)

    # normalize the radio alpha
    ratio_min = np.min(ratio_res)
    ratio_max = np.max(ratio_res)
    for i in range(len(ratio_res)):
        # add a upper bound to the ratio
        if ratio_res[i] >= 5000:
            ratio_res[i] = 5000
        ratio_res[i] = 1.0 + 0.01 * ratio_res[i]
        # ratio_res[i] = 1.5 - 0.3  * (ratio_res[i] - ratio_min) / (ratio_max - ratio_min)
    return ratio_res



from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F
class Ratio_Cross_Entropy(nn.Module):
    r"""
            This criterion is a implemenation of Ratio Loss, which is proposed to solve the imbalanced
            problem in Fderated Learning

                Loss(x, class) = - \alpha  \log(softmax(x)[class])

            The losses are averaged across observations for each minibatch.

            Args:
                alpha(1D Tensor, Variable) : the scalar factor for this criterion
                size_average(bool): By default, the losses are averaged over observations for each minibatch.
                                    However, if the field size_average is set to False, the losses are
                                    instead summed for each minibatch.
        """

    def __init__(self, args, class_num, alpha=None, size_average=False):
        self.args = args
        super(Ratio_Cross_Entropy, self).__init__()
        if alpha is None:
            self.alpha = Variable(torch.ones(class_num, 1))
        else:
            if isinstance(alpha, Variable):
                self.alpha = alpha
            else:
                self.alpha = Variable(alpha)
        self.class_num = class_num
        self.size_average = size_average

    def forward(self, inputs, targets):
        N = inputs.size(0)
        C = inputs.size(1)
        P = F.softmax(inputs)
        # print(inputs)
        # print(P)

        class_mask = inputs.data.new(N, C).fill_(0)
        class_mask = Variable(class_mask)
        ids = targets.view(-1, 1)
        class_mask.scatter_(1, ids.data, 1.)

        if inputs.is_cuda and not self.alpha.is_cuda:
            self.alpha = self.alpha.cuda()
        alpha = self.alpha[ids.data.view(-1)]

        probs = (P * class_mask).sum(1).view(-1, 1)

        log_p = probs.log()

        alpha = alpha.to(self.args.device)
        probs = probs.to(self.args.device)
        log_p = log_p.to(self.args.device)

        batch_loss = - alpha * log_p

        if self.size_average:
            loss = batch_loss.mean()
        else:
            loss = batch_loss.sum()
        return loss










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
        print('Majority Class Accuracy:')
        print('{:.2f}'.format(majority_acc))
        print('Minority Class Accuracy:')
        print('{:.2f}'.format(minority_acc))
        
        wandb.log({"global_acc": global_acc, "majority_acc": majority_acc, "minority_acc": minority_acc})


    def download_params(self):
        return self.global_model.state_dict()


class Local(object):
    def __init__(self,
                 data_client,
                 class_list: int,
                 alpha,
                 size_average,
                 args):
        self.data_client = data_client

        self.device = args.device
        self.class_compose = class_list

        

        self.criterion = CrossEntropyLoss().to(args.device)

        self.local_model = ResNet8(resnet_size=8, scaling=4,
                                        save_activations=False, group_norm_num_groups=None,
                                        freeze_bn=False, freeze_bn_affine=False, num_classes=args.num_classes).to(self.device)
        self.optimizer = SGD(self.local_model.parameters(), lr=args.lr_local_training)

        self.loss_func = Ratio_Cross_Entropy(class_num=args.num_classes, alpha=alpha, size_average=size_average, args=args)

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
                loss = self.loss_func(outputs, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return self.local_model.state_dict()


def Ratio():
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
    
    # _, list_label2indices_train_new = train_long_tail_new(copy.deepcopy(list_label2indices), args.num_classes,
    #                                                   args.imb_factor, args.imb_type, args.size)
    
    list_client2indices = clients_indices(copy.deepcopy(list_label2indices_train_new), args.num_classes,
                                          args.num_clients, args.non_iid_alpha, args.seed)
    original_dict_per_client = show_clients_data_distribution(data_local_training, list_client2indices,
                                                              args.num_classes)
    server = Global(num_classes=args.num_classes,
                          device=args.device,
                          args=args)
    total_clients = list(range(args.num_clients))
    indices2data = Indices2Dataset(data_local_training)

#   ratio************
    list_label2indices_test = classify_label(data_global_test, args.num_classes)
    # print(list_label2indices_test)
    dict_ratio = ratio_loss_data(list_label2indices_test, args.num_classes)
    ratio = None
    indices2data_test = Indices2Dataset(data_global_test)

    for r in tqdm(range(1, args.num_rounds+1), desc='server-training'):
        global_params = server.download_params()

        online_clients = random_state.choice(total_clients, args.num_online_clients, replace=False)

        list_dicts_local_params = []
        list_nums_local_data = []
        # local training
        for client in online_clients:
            indices2data.load(list_client2indices[client])
            data_client = indices2data
            list_nums_local_data.append(len(data_client))
            client = Local(data_client=data_client,
                                class_list=original_dict_per_client[client],
                                alpha=ratio,
                                size_average=True,
                                args=args)
            # local update
            local_params = client.local_train(args, copy.deepcopy(global_params))
            list_dicts_local_params.append(copy.deepcopy(local_params))

        # monitor ratio ******************
        cc_net, cc_loss = [], []
        aux_class = [i for i in range(args.num_classes)]
        for i in aux_class:
            indices2data_test.load(dict_ratio[i])
            cc_local = Local(data_client=indices2data_test,
                                class_list=None,
                                alpha=None,
                                size_average=True,
                                args=args)
            cc_w = cc_local.local_train(args, copy.deepcopy(global_params))
            cc_net.append(copy.deepcopy(cc_w))
        pos = outlier_detect(global_params, cc_net, iter)
        ratio = torch.tensor(whole_determination(pos, copy.deepcopy(global_params), cc_net, num_classes = args.num_classes), dtype=torch.float)
        print(ratio)


        # aggregating local models with Ratio
        fedavg_params = server.initialize_for_model_fusion(list_dicts_local_params, list_nums_local_data)

        server.global_model.load_state_dict(copy.deepcopy(fedavg_params))

        server.global_eval(fedavg_params, data_global_test, args.batch_size_test)
    
    last_10_acc = server.global_acc[-10:]
    print("Last 10 Mean ACC:{:.2f}%".format(sum(last_10_acc) / len(last_10_acc)))
    print("Last 10 Max ACC:{:.2f}%".format(max(last_10_acc)))

    last_majority_acc = server.majority_acc[-1]
    print("Last Majority ACC:{:.2f}%".format(last_majority_acc))

    last_minority_acc = server.minority_acc[-1]
    print("Last Minority ACC:{:.2f}%".format(last_minority_acc))

    print("All is Done!")




if __name__ == '__main__':
    torch.manual_seed(7)  # cpu
    torch.cuda.manual_seed(7)  # gpu
    np.random.seed(7)  # numpy
    random.seed(7)  # random and transforms
    torch.backends.cudnn.deterministic = True  # cudnn
    args = args_parser()
    job_name = args.dataset + "_IF_" + str(args.imb_factor)
    wandb.init(project="aaai2024", group='ratio', name=job_name)
    Ratio()


