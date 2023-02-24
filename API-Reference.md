## Interfaces
`torch.redstone` interfaces are mainly designed around the training loop implementation, `rst.DefaultLoop`.

### `Metric`
A `Metric` is a callable function on feed inputs and model outputs. It also has a name, which is default to the class name of the metric.

Interface requirements:
- `__callable__(self, inputs, model_return) -> torch.Tensor`  
  You need to return a single-element tensor as the metric result for inputs and the model return.

Optionally:
- `@property name(self) -> str`  
  Override the name of the metric. You may also implement this by setting a `name` class attribute, or by setting an instance attribute, e.g., `self.name`.

### `Loss`
A `Loss` is similar to a `Metric`, but it can also access metric values so metrics can be easily aggregated into a loss function.

Interface requirements:
- `__callable__(self, inputs, model_return, metrics) -> torch.Tensor`  
  You need to return a single-element tensor. In most use cases, the loss should be differentiable.

### `Processor`
A `Processor` receives callbacks from the training loop. It can access or modify various aspects of training. `torch.redstone` has several built-in processors: a training process logger, a checkpoint saver, as well as some training techniques like adversarial training.

## Utility Functions
### `seed`
> ```python
> rst.seed(seed: int)
> ```
Seeds Python `random`, `numpy.random` and PyTorch RNG like `torch.rand` and `torch.randn`.

Equivalent to:
```python
torch.manual_seed(seed)
numpy.random.seed(seed)
random.seed(seed)
```

### `torch_to_numpy`
> ```python
> rst.torch_to_numpy(data: Any, strict = False)
> ```
Recursively fetch `torch.Tensor` in `list`, `dict`, `ObjectProxy`, `tuple`, `set` as numpy array. Different from `Tensor.numpy()`, the function also supports tensors on GPU and in gradient graphs.

Any element that is neither a recognized container nor an object with `.detach` method is returned as-is by default. An error will be raised in this case if `strict` is set to `True`.

### `torch_to`
> ```python
> rst.torch_to(data: Any, reference: Union[str, torch.device, torch.Tensor], strict = False)
> ```
Recursively send `torch.Tensor` in `list`, `dict`, `ObjectProxy`, `tuple`, `set` to `reference` (calls `.to` on each element).

Any element that is neither a recognized container nor an object with `.to` method is returned as-is by default. An error will be raised in this case if `strict` is set to `True`.

### `supercat`
> ```python
> rst.supercat(tensors: Sequence[Tensor], dim: int = 0)
> ```
Similar to `torch.cat`, but supports broadcasting. If the tensors have different number of dimensions,
singleton dimensions are prepended first to align the dimensions.

For example:
```python3
import torch
import torch_redstone as rst
a = torch.randn(8, 32)
b = torch.randn(16, 1, 64)
c = rst.supercat([a, b], 2)
print(c.shape)
# torch.Size([16, 8, 96])
```
The `supercat` executes as follows:
1. A singleton dimension is prepended to `a` into shape `[1, 8, 32]`.
2. `a` and `b` are broadcast except for the dimension (2) to be concatenated. Now they are of shape `[16, 8, 32]` and `[16, 8, 64]`.
3. The tensors are concatenated on dimension 2.

### `xcat`
> ```python3
> rst.xcat(tensors: Sequence[Tensor], dim: int = 0)
> ```
An eXtended `torch.cat` that supports broadcasting. Alias of `rst.supercat`.

### `xreshape`
> ```python3
> rst.xreshape(tensor: torch.Tensor, shape: Sequence[int], s: Optional[int], e: Optional[int], dim: Optional[int])
> ```
Similar to `torch.reshape`, but supports reshaping a section (`s`-th dim to `e`-th dim, both ends included) of the shape.

If `dim` is set, `s` and `e` will be set to `dim`. An error will be raised if both `dim` and `s` or `e` is set.
If either `s` or `e` is None, the reshape will start from the beginning or go through the end of the shape, respectively.

Sample shapes:
```
[K, A * B, C] -- xreshape [A, B] dim 1 --> [K, A, B, C]
[K, A * B, C * D] -- xreshape [A, -1, D] s -2 --> [K, A, B * C, D]
```

## Utility NN Modules
### `MLP`
> ```python3
> rst.MLP(sizes: List[int], n_group_dims = 0, activation: = F.relu, norm = 'batch')
> ```

Subclass of `torch.nn.Module`.

Basic multi-layer perceptron (MLP), also called dense or fully connected (FC) networks. Normalization and activations are configurable.

**Note**: The output layer is also normalized and activated.

Parameters:
+ sizes: sizes of layers, including the input. `[n_in, h_1, h_2, ..., n_out]`.
+ n_group_dims: 0 if input is of shape `[B, C]`, 1 if `[B, C, N]`, 2 if `[B, C, H, W]`, 3 if `[B, C, D, H, W]`.
+ activation: a `Tensor -> Tensor` function. Defaults to `torch.relu`.
+ norm: 'batch', 'instance', or `None`. Normalization layers type.

### `Lambda`
> ```python3
> rst.Lambda(lam: Callable)
> ```

Subclass of `torch.nn.Module`.

Executes a lambda function `lam` in `forward`.

Example:
```python3
import torch
import torch_redstone as rst

net = torch.nn.Sequential(rst.Lambda(lambda x: x * 2))
print(net(torch.ones(5)))
# tensor([2., 2., 2., 2., 2.])
```

## Utility Classes
### `Meter`
> ```python3
> rst.Meter()
> ```
A meter utility to track the average statistics (loss, accuracy, etc.) during an epoch.

Example:
```python3
import torch
import torch_redstone as rst

meter = rst.Meter()
meter.u('acc', 1)
meter.u('acc', 0)
print(meter['acc'])
# 0.5
```

## Polyfills
Polyfills are implemented in `torch_redstone/polyfill.py` in the class `Polyfill` to make available new functions in PyTorch for older PyTorch versions.

The available polyfills are:
| PyTorch Function | PyTorch Version |
| :-: | :-: |
| [`torch.cdist`](https://pytorch.org/docs/1.6.0/generated/torch.cdist.html#torch.cdist) | 1.3 |
| [`torch.square`](https://pytorch.org/docs/1.5.0/torch.html#torch.square) | 1.5 |
| [`torch.absolute`](https://pytorch.org/docs/stable/generated/torch.absolute.html) | 1.6 |
| [`torch.arccos`](https://pytorch.org/docs/stable/generated/torch.arccos.html) | 1.7 |
| [`torch.arcsin`](https://pytorch.org/docs/stable/generated/torch.arcsin.html) | 1.7 |
| [`torch.arctan`](https://pytorch.org/docs/stable/generated/torch.arctan.html) | 1.7 |
| [`torch.broadcast_to`](https://pytorch.org/docs/1.8.0/generated/torch.broadcast_to.html#torch.broadcast_to) | 1.8 |
