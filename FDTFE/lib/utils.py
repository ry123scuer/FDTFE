import numpy as np
import torch
import pickle
import random
import os
import json
import pywt


class StandardScaler:
    """
    Standard the input
    https://github.com/nnzhan/Graph-WaveNet/blob/master/util.py
    """

    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def fit_transform(self, data):
        self.mean = data.mean()
        self.std = data.std()

        return (data - self.mean) / self.std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean

def disentangle(x, w, j):
    x = x.permute(0, 3, 1, 2)  # [S,D,N,T] 32b,1f,307n,12t
    t = x.cpu()
    t = t.detach().numpy()
    coef = pywt.wavedec(t, w, level=j)  # 返回值coeffs包含每一层分解的系数。第一个元素为低频，后面高频信号
    coefl = [coef[0]]               # 8，96，307，36
    for i in range(len(coef) - 1):
        coefl.append(None)
    coefh = [None]
    for i in range(len(coef) - 1):
        coefh.append(coef[i + 1])   # 8，152，307，6
    # xl = pywt.waverec(coefl, w).transpose(0, 3, 2, 1)  # 通过给定的小波系数重构原始信号 8b，12，307，152
    # xh = pywt.waverec(coefh, w).transpose(0, 3, 2, 1)  # 8，96，307，36
    xl = coefl[0].transpose(0, 3, 2, 1)
    xh = coefh[1].transpose(0, 3, 2, 1)
    # xl = torch.from_numpy(xl).float().cuda()
    # xl = torch.from_numpy(xl).float().cuda()

    return xl, xh

def masked_mae_loss(preds, labels, null_val=0.0):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels != null_val
    mask = mask.float()
    mask /= torch.mean((mask))
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds - labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


class MaskedMAELoss:
    def _get_name(self):
        return self.__class__.__name__

    def __call__(self, preds, labels, null_val=0.0):
        return masked_mae_loss(preds, labels, null_val)


def print_log(*values, log=None, end="\n"):
    print(*values, end=end)
    if log:
        if isinstance(log, str):
            log = open(log, "a")
        print(*values, file=log, end=end)
        log.flush()


def load_pickle(pickle_file):
    try:
        with open(pickle_file, "rb") as f:
            pickle_data = pickle.load(f)
    except UnicodeDecodeError as e:
        with open(pickle_file, "rb") as f:
            pickle_data = pickle.load(f, encoding="latin1")
    except Exception as e:
        print("Unable to load data ", pickle_file, ":", e)
        raise
    return pickle_data


def seed_everything(seed):
    random.seed(seed)           # 1. 设置Python内置的random模块的全局随机种子
    os.environ["PYTHONHASHSEED"] = str(seed)        # 2. 设置Python的哈希种子，使得哈希函数的行为是可预测的。这在某些使用字典和集合的操作中可能会影响顺序，从而影响结果。
    np.random.seed(seed)                # 3. 设置Numpy库的全局随机种子
    torch.manual_seed(seed)             # 4. 设置PyTorch库的CPU部分的随机种子
    torch.cuda.manual_seed(seed)        # 5. 设置PyTorch库的GPU部分的随机种子。如果使用多块GPU进行并行计算，确保所有GPU的随机数生成器都使用相同的种子。
    torch.cuda.manual_seed_all(seed)  # multi-GPU
    torch.backends.cudnn.deterministic = True             # 确保使用确定性算法。这对结果的可复现性非常重要，但可能会影响计算性能。
    torch.backends.cudnn.benchmark = False                #7. 关闭CuDNN的自动优化功能。这可以保证每次运行的计算图和内存分配都是一致的，从而提高结果的可复现性。


def set_cpu_num(cpu_num: int):
    os.environ["OMP_NUM_THREADS"] = str(cpu_num)
    os.environ["OPENBLAS_NUM_THREADS"] = str(cpu_num)
    os.environ["MKL_NUM_THREADS"] = str(cpu_num)
    os.environ["VECLIB_MAXIMUM_THREADS"] = str(cpu_num)
    os.environ["NUMEXPR_NUM_THREADS"] = str(cpu_num)
    torch.set_num_threads(cpu_num)


class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return f"Shape: {obj.shape}"
        elif isinstance(obj, torch.device):
            return str(obj)
        else:
            return super(CustomJSONEncoder, self).default(obj)


def vrange(starts, stops):
    """Create ranges of integers for multiple start/stop

    Parameters:
        starts (1-D array_like): starts for each range
        stops (1-D array_like): stops for each range (same shape as starts)
        
        Lengths of each range should be equal.

    Returns:
        numpy.ndarray: 2d array for each range
        
    For example:

        >>> starts = [1, 2, 3, 4]
        >>> stops  = [4, 5, 6, 7]
        >>> vrange(starts, stops)
        array([[1, 2, 3],
               [2, 3, 4],
               [3, 4, 5],
               [4, 5, 6]])

    Ref: https://codereview.stackexchange.com/questions/83018/vectorized-numpy-version-of-arange-with-multiple-start-stop
    """
    stops = np.asarray(stops)
    l = stops - starts  # Lengths of each range. Should be equal, e.g. [12, 12, 12, ...]
    assert l.min() == l.max(), "Lengths of each range should be equal."
    indices = np.repeat(stops - l.cumsum(), l) + np.arange(l.sum())
    return indices.reshape(-1, l[0])


def print_model_params(model):
    param_count = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            print("%-40s\t%-30s\t%-30s" % (name, list(param.shape), param.numel()))
            param_count += param.numel()
    print("%-40s\t%-30s" % ("Total trainable params", param_count))
