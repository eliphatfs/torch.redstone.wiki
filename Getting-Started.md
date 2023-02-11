## Installation

`torch.redstone` can be installed via pip.
```sh
pip install torch.redstone
```
You will have to install [PyTorch](https://pytorch.org/) separately. `torch.redstone` works with any version (CPU/CUDA/ROCm) of `torch`.

## Using `torch.redstone`
The main namespace of `torch.redstone` is `torch_redstone`.
```python
import torch_redstone as rst
print(rst.version.__version__)
# Sample output: 0.0.1
```
An alias of `torch.redstone` is also installed. However, if `torch` and `torch.redstone` is installed in different locations (for example, `torch` is installed to system directories with root permission while `torch.redstone` is installed in local user space), python won't find the `torch.redstone` alias correctly. Thus, it is recommended to use the `torch_redstone` namespace.
```python
import torch.redstone as rst  # not recommended, use `torch_redstone` instead
print(rst.version.__version__)
# Sample output: 0.0.1
```

## Next Steps
+ [[API Reference|API Reference]]
+ [[Tutorial: MNIST in 20 lines|Tutorial: MNIST]]