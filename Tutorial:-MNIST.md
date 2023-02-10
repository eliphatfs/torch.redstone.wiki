```python3
import torch
import torchvision
import torch_redstone as rst
import torch.nn.functional as F


class Acc(rst.Metric):
    def __call__(self, inputs, model_return) -> torch.Tensor:
        return (model_return.argmax(-1) == inputs.y).float().mean()


class Loss(rst.Metric):
    def __call__(self, inputs: rst.ObjectProxy, model_return) -> torch.Tensor:
        return F.cross_entropy(model_return, inputs.y)


class MNIST(torchvision.datasets.MNIST):
    def __getitem__(self, index: int):
        x, y = super().__getitem__(index)
        return rst.ObjectProxy(x=x, y=y)


class MNISTTask(rst.Task):
    def __init__(self) -> None:
        super().__init__()
        self.tr = torchvision.transforms.ToTensor()
        self.train = MNIST('logs', True, self.tr, download=True)
        self.test = MNIST('logs', False, self.tr, download=True)

    def data(self):
        return self.train, self.test

    def metrics(self):
        return [Acc(), Loss()]


def main(epochs=10, quiet=False):
    model = torch.nn.Sequential(
        rst.Lambda(lambda inputs: torch.cat([inputs.x] * 3, 1)),
        torchvision.models.resnet18(num_classes=10)
    )
    if torch.cuda.is_available():
        model = model.cuda()
    loop = rst.DefaultLoop(
        model, MNISTTask(), optimizer='adam',
        processors=[rst.Logger(), rst.BestSaver(verbose=0 if quiet else 1)],
        batch_size=256
    )
    metrics = loop.run(epochs, train=True, val=True, quiet=quiet)
    if not quiet:
        print("Final accuracy", metrics.val.metrics.acc)


if __name__ == '__main__':
    main()
```

```plain
T 00 Acc: 0.9634 Loss: 0.1191: 100%|████████████████████████████████████████████████████████| 235/235 [00:13<00:00, 17.22it/s]
V 00 Acc: 0.9846 Loss: 0.0477: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 34.43it/s] 
New best!
T 01 Acc: 0.9853 Loss: 0.0474: 100%|████████████████████████████████████████████████████████| 235/235 [00:10<00:00, 22.60it/s]
V 01 Acc: 0.9759 Loss: 0.0795: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 37.54it/s] 
T 02 Acc: 0.9886 Loss: 0.0369: 100%|████████████████████████████████████████████████████████| 235/235 [00:10<00:00, 22.49it/s]
V 02 Acc: 0.9805 Loss: 0.0601: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 37.07it/s] 
T 03 Acc: 0.9916 Loss: 0.0272: 100%|████████████████████████████████████████████████████████| 235/235 [00:10<00:00, 22.66it/s]
V 03 Acc: 0.9889 Loss: 0.0338: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 37.49it/s] 
New best!
T 04 Acc: 0.9915 Loss: 0.0269: 100%|████████████████████████████████████████████████████████| 235/235 [00:10<00:00, 22.22it/s]
V 04 Acc: 0.9902 Loss: 0.0307: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 37.52it/s] 
New best!
T 05 Acc: 0.9932 Loss: 0.0206: 100%|████████████████████████████████████████████████████████| 235/235 [00:10<00:00, 22.63it/s]
V 05 Acc: 0.9881 Loss: 0.0364: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 37.54it/s] 
T 06 Acc: 0.9947 Loss: 0.0176: 100%|████████████████████████████████████████████████████████| 235/235 [00:10<00:00, 22.56it/s]
V 06 Acc: 0.9925 Loss: 0.0257: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 37.41it/s] 
New best!
T 07 Acc: 0.9953 Loss: 0.0152: 100%|████████████████████████████████████████████████████████| 235/235 [00:10<00:00, 22.71it/s]
V 07 Acc: 0.9896 Loss: 0.0391: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 37.86it/s]
T 08 Acc: 0.9954 Loss: 0.0145: 100%|████████████████████████████████████████████████████████| 235/235 [00:10<00:00, 22.63it/s]
V 08 Acc: 0.9918 Loss: 0.0263: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 37.37it/s] 
T 09 Acc: 0.9953 Loss: 0.0150: 100%|████████████████████████████████████████████████████████| 235/235 [00:10<00:00, 22.59it/s] 
V 09 Acc: 0.9917 Loss: 0.0297: 100%|██████████████████████████████████████████████████████████| 40/40 [00:01<00:00, 36.95it/s] 
Final accuracy 0.99169921875
```