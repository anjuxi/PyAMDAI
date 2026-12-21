"""张量与算子引擎：所有计算通过 GpuContext 在显存上完成。"""

import math
from array import array
from pyamdc import AI_KERNELS, CL_MEM_READ_WRITE, GpuContext
ROW_GROUP = 64
COL_GROUP = 64
TILE = 16
class Tensor:
    # 二维 FP32 显存张量的轻量句柄，形状与设备缓冲区一起保存。
    def __init__(self, buf, rows, cols):
        self.buf = buf
        self.rows = rows
        self.cols = cols
    def count(self):
        return self.rows * self.cols
    @property
    def shape(self):
        return self.rows, self.cols
    def __repr__(self):
        return f"Tensor(shape=({self.rows}, {self.cols}))"
class Engine:
    # 持有上下文与全部内核，一次初始化后供多层网络复用。
    def __init__(self, device_index=0):
        self._gpu = GpuContext().init(device_index)
        self._program = self._gpu.build(AI_KERNELS)
        names = [
            "gemm_ex", "add_bias", "relu_fwd", "relu_bwd", "gelu_fwd", "gelu_bwd",
            "layernorm_fwd", "layernorm_bwd", "layernorm_param_grad", "bias_grad",
            "softmax_ce_fwd", "softmax_ce_bwd", "sgd_update", "adam_update", "fill_value",
            "softmax_mask_fwd", "softmax_mask_bwd", "copy_rect", "accum_rect",
            "axpy_values", "scale_values", "embedding_lookup", "embedding_backward",
            "sigmoid_fwd", "sigmoid_bwd", "tanh_fwd", "tanh_bwd", "multiply_values",
            "softmax_fwd", "mse_fwd", "mse_bwd", "bce_fwd", "bce_bwd",
            "sgd_momentum_update", "adamw_update", "sum_squares",
            "silu_fwd", "silu_bwd", "rmsnorm_fwd", "rmsnorm_bwd",
            "rmsnorm_param_grad", "rope_fwd", "rope_bwd",
        ]
        self._kernels = {name: self._gpu.get_kernel(self._program, name) for name in names}
    @property
    def info(self):
        return self._gpu.info()
    @staticmethod
    def list_devices():
        return GpuContext.list_devices()
    def close(self):
        self._gpu.release()
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
    def _set_args(self, kernel_name, values):
        # 把张量自动解成设备缓冲区，调用方只需传 Python 值。
        kernel = self._kernels[kernel_name]
        for index, value in enumerate(values):
            self._gpu.set_arg(kernel, index, value.buf if isinstance(value, Tensor) else value)
    def _run(self, kernel_name, global_size, local_size=256):
        self._gpu.launch(self._kernels[kernel_name], global_size, local_size)
    def _run_2d(self, kernel_name, gx, gy, lx=TILE, ly=TILE):
        # 二维启动要求整除，先补齐到工作组的整数倍。
        rounded_x = ((gx + lx - 1) // lx) * lx
        rounded_y = ((gy + ly - 1) // ly) * ly
        self._gpu.launch_2d(self._kernels[kernel_name], rounded_x, rounded_y, lx, ly)
    def _allocate(self, rows, cols):
        for name, value in (("rows", rows), ("cols", cols)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Tensor {name} must be an int.")
            if value <= 0:
                raise ValueError(f"Tensor {name} must be positive.")
        return Tensor(self._gpu.alloc_buffer(rows * cols * 4, CL_MEM_READ_WRITE), rows, cols)
    def _check_indices(self, indices, limit, what):
        # 索引越界会让 OpenCL 内核越界读表，在主机侧拦住。
        # 校验结果按 (表行数, 用途) 缓存在张量上，省掉每个前向的整批下载。
        cache_key = ("indices_ok", limit, what)
        checked = getattr(indices, "_validations", None)
        if checked is None:
            checked = set()
            indices._validations = checked
        if cache_key in checked:
            return
        values = self.to_host(indices)
        for value in values:
            if not math.isfinite(value) or value != int(value):
                raise ValueError(f"{what} must contain finite integer indices.")
            index = int(value)
            if not 0 <= index < limit:
                raise IndexError(f"{what} index {index} is outside [0, {limit}).")
        checked.add(cache_key)

    def zeros(self, rows, cols):
        result = self._allocate(rows, cols)
        # 直接用驱动的 fill_buffer，比启动 fill_value 内核少一次入队。
        self._gpu.fill_buffer(result.buf, 0)
        return result
    def from_host(self, values, rows, cols):
        if len(values) != rows * cols:
            raise ValueError("Upload data length does not match rows*cols.")
        result = self._allocate(rows, cols)
        self._gpu.upload(result.buf, array("f", values))
        return result
    def to_host(self, tensor):
        result = array("f")
        result.frombytes(self._gpu.download(tensor.buf))
        return result.tolist()
    def fill(self, tensor, value):
        self._set_args("fill_value", [tensor, float(value), tensor.count()])
        self._run("fill_value", tensor.count())
    def clone(self, tensor):
        # 反向常需保留前向原值，这里在设备内复制，不绕回主机。
        result = self._allocate(tensor.rows, tensor.cols)
        self._gpu.copy_buffer(tensor.buf, result.buf, tensor.count() * 4)
        return result
    def _gemm(self, a, b, rows, cols, inner, trans_a, trans_b):
        # 三种矩阵乘共用一个内核，只靠转置标志区分。
        result = self._allocate(rows, cols)
        self._set_args("gemm_ex", [a, b, result, rows, cols, inner, trans_a, trans_b])
        self._run_2d("gemm_ex", cols, rows)
        return result
    def matmul(self, a, b):
        if a.cols != b.rows:
            raise ValueError("matmul requires A.cols == B.rows.")
        return self._gemm(a, b, a.rows, b.cols, a.cols, 0, 0)
    def matmul_tn(self, a, b):
        if a.rows != b.rows:
            raise ValueError("matmul_tn requires equal row counts.")
        return self._gemm(a, b, a.cols, b.cols, a.rows, 1, 0)
    def matmul_nt(self, a, b):
        if a.cols != b.cols:
            raise ValueError("matmul_nt requires equal column counts.")
        return self._gemm(a, b, a.rows, b.rows, a.cols, 0, 1)
    def add_bias(self, tensor, bias):
        if bias.rows != 1 or bias.cols != tensor.cols:
            raise ValueError("add_bias requires bias shaped 1 x cols.")
        self._set_args("add_bias", [tensor, bias, tensor.rows, tensor.cols])
        self._run_2d("add_bias", tensor.cols, tensor.rows)
    def relu(self, tensor):
        self._set_args("relu_fwd", [tensor, tensor.count()])
        self._run("relu_fwd", tensor.count())
    def relu_backward(self, z, dz):
        self._set_args("relu_bwd", [z, dz, dz.count()])
        self._run("relu_bwd", dz.count())
    def gelu(self, tensor):
        self._set_args("gelu_fwd", [tensor, tensor.count()])
        self._run("gelu_fwd", tensor.count())
    def gelu_backward(self, z, dz):
        self._set_args("gelu_bwd", [z, dz, dz.count()])
        self._run("gelu_bwd", dz.count())
    def bias_grad(self, grad):
        # 偏置梯度按列求和，结果压成 1 行。
        result = self._allocate(1, grad.cols)
        self._set_args("bias_grad", [grad, result, grad.rows, grad.cols])
        self._run("bias_grad", grad.cols, COL_GROUP)
        return result
    def layernorm_forward(self, x, gamma, beta, eps=1e-5):
        if gamma.shape != (1, x.cols) or beta.shape != (1, x.cols):
            raise ValueError("LayerNorm gamma and beta must be 1 x cols.")
        y = self._allocate(x.rows, x.cols)
        mean = self._allocate(x.rows, 1)
        inv_std = self._allocate(x.rows, 1)
        self._set_args("layernorm_fwd", [x, gamma, beta, y, mean, inv_std, x.cols, float(eps)])
        self._run("layernorm_fwd", x.rows * ROW_GROUP, ROW_GROUP)
        return y, mean, inv_std
    def layernorm_backward(self, x, gamma, dout, mean, inv_std, dgamma, dbeta):
        # mean 和 inv_std 留给反向复用。
        dx = self._allocate(x.rows, x.cols)
        self._set_args("layernorm_bwd", [x, gamma, dout, mean, inv_std, dx, x.cols])
        self._run("layernorm_bwd", x.rows * ROW_GROUP, ROW_GROUP)
        self._set_args("layernorm_param_grad", [x, dout, mean, inv_std, dgamma, dbeta, x.rows, x.cols])
        self._run("layernorm_param_grad", x.cols, COL_GROUP)
        return dx
    def softmax_ce_forward(self, logits, targets):
        if targets.shape != (logits.rows, 1):
            raise ValueError("targets must be rows x 1.")
        self._check_indices(targets, logits.cols, "Cross-entropy target")
        probs = self._allocate(logits.rows, logits.cols)
        losses = self._allocate(logits.rows, 1)
        self._set_args("softmax_ce_fwd", [logits, targets, probs, losses, logits.cols])
        self._run("softmax_ce_fwd", logits.rows * ROW_GROUP, ROW_GROUP)
        return probs, losses
    def softmax_ce_backward(self, probs, targets):
        # 返回的是 dlogits：softmax 与交叉熵合并后梯度简化为 probs - one_hot。
        dlogits = self._allocate(probs.rows, probs.cols)
        self._set_args("softmax_ce_bwd", [probs, targets, dlogits, probs.cols, 1.0 / probs.rows])
        self._run("softmax_ce_bwd", probs.rows * ROW_GROUP, ROW_GROUP)
        return dlogits
    def softmax_attn(self, scores, scale):
        # 注意力专用 softmax，内核内会把上三角（未来位置）屏蔽掉。
        probs = self._allocate(scores.rows, scores.cols)
        self._set_args("softmax_mask_fwd", [scores, probs, scores.cols, float(scale)])
        self._run("softmax_mask_fwd", scores.rows * ROW_GROUP, ROW_GROUP)
        return probs
    def softmax_attn_backward(self, probs, dprobs, scale):
        ds = self._allocate(probs.rows, probs.cols)
        self._set_args("softmax_mask_bwd", [probs, dprobs, ds, probs.cols, float(scale)])
        self._run("softmax_mask_bwd", probs.rows * ROW_GROUP, ROW_GROUP)
        return ds
    def copy_rect(self, src, src_row, src_col, dst, dst_row, dst_col, rows, cols):
        offsets = (src_row, src_col, dst_row, dst_col, rows, cols)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in offsets):
            raise TypeError("Rectangular copy offsets and sizes must be ints.")
        if rows <= 0 or cols <= 0:
            raise ValueError("Rectangular copy rows and cols must be positive.")
        if min(src_row, src_col, dst_row, dst_col) < 0:
            raise ValueError("Rectangular copy offsets must be non-negative.")
        if src_row + rows > src.rows or src_col + cols > src.cols:
            raise ValueError("Rectangular copy exceeds the source tensor.")
        if dst_row + rows > dst.rows or dst_col + cols > dst.cols:
            raise ValueError("Rectangular copy exceeds the target tensor.")
        self._set_args("copy_rect", [
            src, src.cols, dst, dst.cols, src_row, src_col, dst_row, dst_col, rows, cols,
        ])
        self._run_2d("copy_rect", cols, rows)
    def accum_rect(self, src, dst, dst_row, dst_col, rows, cols):
        # 多头梯度先各算各的，再累加回同一块参数梯度。
        offsets = (dst_row, dst_col, rows, cols)
        if any(isinstance(value, bool) or not isinstance(value, int) for value in offsets):
            raise TypeError("Rectangular accumulation offsets and sizes must be ints.")
        if rows <= 0 or cols <= 0 or min(dst_row, dst_col) < 0:
            raise ValueError("Rectangular accumulation needs positive sizes and non-negative offsets.")
        if rows > src.rows or cols > src.cols:
            raise ValueError("Rectangular accumulation exceeds the source tensor.")
        if dst_row + rows > dst.rows or dst_col + cols > dst.cols:
            raise ValueError("Rectangular accumulation exceeds the target tensor.")
        self._set_args("accum_rect", [src, src.cols, dst, dst.cols, dst_row, dst_col, rows, cols])
        self._run_2d("accum_rect", cols, rows)
    def axpy(self, a, b, alpha=1.0):
        if a.count() != b.count():
            raise ValueError("axpy requires two tensors of the same size.")
        self._set_args("axpy_values", [a, b, float(alpha), a.count()])
        self._run("axpy_values", a.count())
    def scale(self, tensor, alpha):
        self._set_args("scale_values", [tensor, float(alpha), tensor.count()])
        self._run("scale_values", tensor.count())
    def index_select(self, table, indices):
        self._check_indices(indices, table.rows, "Embedding index")
        result = self._allocate(indices.rows, indices.cols * table.cols)
        self._set_args("embedding_lookup", [table, indices, result, indices.rows, indices.cols, table.cols])
        self._run_2d("embedding_lookup", result.cols, result.rows)
        return result
    def index_select_backward(self, table_grad, indices, grad):
        expected = indices.rows * indices.cols * table_grad.cols
        if grad.count() != expected:
            raise ValueError("Embedding gradient size does not match the index window.")
        self._set_args("embedding_backward", [
            table_grad, indices, grad, indices.rows, indices.cols, table_grad.cols,
        ])
        self._run_2d("embedding_backward", indices.cols * table_grad.cols, indices.rows)
    def sgd_update(self, param, grad, lr):
        self._set_args("sgd_update", [param, grad, float(lr), param.count()])
        self._run("sgd_update", param.count())
    def adam_update(self, param, grad, moment, velocity, lr, step):
        # step 从 1 开始，这里现算偏差校正系数，省去外部传参。
        if step < 1:
            raise ValueError("Adam step must start at 1.")
        bias_corr1 = 1.0 - 0.9 ** step
        bias_corr2 = 1.0 - 0.999 ** step
        self._set_args("adam_update", [
            param, grad, moment, velocity, float(lr), float(bias_corr1), float(bias_corr2), param.count(),
        ])
        self._run("adam_update", param.count())
    def sigmoid(self, tensor):
        self._set_args("sigmoid_fwd", [tensor, tensor.count()])
        self._run("sigmoid_fwd", tensor.count())
    def sigmoid_backward(self, y, dy):
        self._set_args("sigmoid_bwd", [y, dy, dy.count()])
        self._run("sigmoid_bwd", dy.count())
    def tanh(self, tensor):
        self._set_args("tanh_fwd", [tensor, tensor.count()])
        self._run("tanh_fwd", tensor.count())
    def tanh_backward(self, y, dy):
        self._set_args("tanh_bwd", [y, dy, dy.count()])
        self._run("tanh_bwd", dy.count())
    def multiply(self, a, b):
        if a.count() != b.count():
            raise ValueError("multiply requires two tensors of the same size.")
        self._set_args("multiply_values", [a, b, a.count()])
        self._run("multiply_values", a.count())
    def softmax_forward(self, x):
        probs = self._allocate(x.rows, x.cols)
        self._set_args("softmax_fwd", [x, probs, x.cols])
        self._run("softmax_fwd", x.rows * ROW_GROUP, ROW_GROUP)
        return probs
    def softmax_backward(self, probs, dprobs):
        result = self._allocate(probs.rows, probs.cols)
        self._set_args("softmax_mask_bwd", [probs, dprobs, result, probs.cols, 1.0])
        self._run("softmax_mask_bwd", probs.rows * ROW_GROUP, ROW_GROUP)
        return result
    def mse_forward(self, pred, target):
        if pred.count() != target.count():
            raise ValueError("MSE requires predictions and targets to have the same size.")
        losses = self._allocate(pred.rows, pred.cols)
        self._set_args("mse_fwd", [pred, target, losses, pred.count()])
        self._run("mse_fwd", pred.count())
        return losses
    def mse_backward(self, pred, target):
        grad = self._allocate(pred.rows, pred.cols)
        self._set_args("mse_bwd", [pred, target, grad, pred.count()])
        self._run("mse_bwd", pred.count())
        return grad
    def bce_forward(self, pred, target):
        if pred.count() != target.count():
            raise ValueError("BCE requires predictions and targets to have the same size.")
        losses = self._allocate(pred.rows, pred.cols)
        self._set_args("bce_fwd", [pred, target, losses, pred.count()])
        self._run("bce_fwd", pred.count())
        return losses
    def bce_backward(self, pred, target):
        grad = self._allocate(pred.rows, pred.cols)
        self._set_args("bce_bwd", [pred, target, grad, pred.count()])
        self._run("bce_bwd", pred.count())
        return grad
    def sgd_momentum_update(self, param, grad, velocity, lr, momentum, weight_decay=0.0):
        self._set_args("sgd_momentum_update", [
            param, grad, velocity, float(lr), float(momentum), float(weight_decay), param.count(),
        ])
        self._run("sgd_momentum_update", param.count())
    def adamw_update(self, param, grad, moment, velocity, lr, step, weight_decay=0.01):
        # 权重衰减与自适应学习率解耦，单独作为一项传给内核。
        if step < 1:
            raise ValueError("AdamW step must start at 1.")
        bias_corr1 = 1.0 - 0.9 ** step
        bias_corr2 = 1.0 - 0.999 ** step
        self._set_args("adamw_update", [
            param, grad, moment, velocity, float(lr), float(weight_decay),
            float(bias_corr1), float(bias_corr2), param.count(),
        ])
        self._run("adamw_update", param.count())
    def sum_squares(self, tensor):
        result = self._allocate(1, 1)
        self._set_args("sum_squares", [tensor, result, tensor.count()])
        self._run("sum_squares", ROW_GROUP, ROW_GROUP)
        return self.to_host(result)[0]
    def silu(self, tensor, inplace=True):
        # SiLU(x) = x * sigmoid(x)，SwiGLU 的门控激活。
        target = tensor if inplace else self.clone(tensor)
        self._set_args("silu_fwd", [target, target.count()])
        self._run("silu_fwd", target.count())
        return target
    def silu_backward(self, x, dx):
        # x 是前向输入原值，dx 会被原地乘上 silu 导数。
        self._set_args("silu_bwd", [x, dx, dx.count()])
        self._run("silu_bwd", dx.count())
        return dx
    def rmsnorm_forward(self, x, gamma, eps=1e-6):
        # 按行 RMS 归一化，只缩放不平移；inv 供反向复用。
        y = self._allocate(x.rows, x.cols)
        inv = self._allocate(x.rows, 1)
        self._set_args("rmsnorm_fwd", [x, gamma, y, inv, x.cols, float(eps)])
        self._run("rmsnorm_fwd", x.rows * ROW_GROUP, ROW_GROUP)
        return y, inv
    def rmsnorm_backward(self, x, gamma, dout, inv, dgamma):
        dx = self._allocate(x.rows, x.cols)
        self._set_args("rmsnorm_bwd", [x, gamma, dout, inv, dx, x.cols])
        self._run("rmsnorm_bwd", x.rows * ROW_GROUP, ROW_GROUP)
        self._set_args("rmsnorm_param_grad", [x, dout, inv, dgamma, x.rows, x.cols])
        self._run("rmsnorm_param_grad", x.cols, COL_GROUP)
        return dx
    def rope(self, x, dim, heads, head_dim, base=10000.0, backward=False, inplace=False):
        # 每个 work-item 只读写自己那一对相邻维度，可以原地计算省掉一次分配。
        result = x if inplace else self._allocate(x.rows, x.cols)
        kernel = "rope_bwd" if backward else "rope_fwd"
        total = x.rows * (dim // 2)
        self._set_args(kernel, [x, result, dim, heads, head_dim, float(base), total])
        self._run(kernel, total)
        return result
    def finish(self):
        self._gpu.synchronize()
