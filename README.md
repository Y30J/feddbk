# [Official] FedDBK: Federated Learning on Heterogeneous and Long-Tailed Data via Dual-Branch Network and Knowledge Distillation

This repository is the official implementation of "FedDBK: Federated Learning on Heterogeneous and Long-Tailed Data via Dual-Branch Network and Knowledge Distillation".


## Dataset

- CIFAR-10
- CIFAR-100
- SVHN-LT


## Parameters

The following arguments to the `./options.py` file control the important parameters of the experiment.

| Argument                    | Description                                       |
| --------------------------- | ------------------------------------------------- |
| `num_classes`               | Number of classes                                 |
| `num_clients`               | Number of all clients.                            |
| `num_online_clients`        | Number of participating local clients.            |
| `num_rounds`                | Number of communication rounds.                   |
| `num_epochs_local_training` | Number of local epochs.                           |
| `batch_size_local_training` | Batch size of local training.                     |
| `lr_local_training`         | Learning rate of client updating.                 |
| `non_iid_alpha`             | Control the degree of heterogeneity.              |
| `imb_factor`                | Control the degree of imbalance.                  |



## Usage

Here is an example to run FedDBK on CIFAR-10 with imb_factor=0.01:

```python
python main.py --num_classes=10 \ 
--num_clients=20 \
--num_online_clients=8 \
--num_rounds=200 \
--num_epochs_local_training=5 \
--batch_size_local_training=32 \
--lr_local_training=0.1 \
--non-iid_alpha=0.5 \
--imb_factor=0.01 \ 
```

# Acknowledgements

This codebase was adapted from https://github.com/shangxinyi/CReFF-FL.