# 二维单精度张量与算子引擎，上层不需要直接处理 OpenCL 参数和队列。
from array import array;

from .kernels import AI_KERNELS;
try:
    from pyamdc import CL_MEM_READ_WRITE, GpuContext;
    from pyamdc import runtime as rt;
except ImportError as error:
    raise ImportError("缺少 PyAMDC 后端，请先执行 pip install pyamdc。") from error;

V_行工作组 = 64;
V_列工作组 = 64;
V_分块尺寸 = 16;


class Tensor:
    def __init__(self, buf, rows, cols):
        # 功能：保存显存缓冲区和二维形状。
        # 参数：buf 是 PyAMDC 缓冲区，rows 和 cols 是行列数。
        # 返回值：张量对象。
        self.buf = buf;
        self.rows = rows;
        self.cols = cols;

    def count(self):
        # 功能：计算元素总数。
        # 参数：无。
        # 返回值：行数乘列数。
        return self.rows * self.cols;

    @property
    def shape(self):
        # 功能：提供便于打印和检查的形状。
        # 参数：无。
        # 返回值：二元组。
        return self.rows, self.cols;

    def __repr__(self):
        # 功能：调试和打印时直接显示形状，免得再去看 rows 和 cols。
        # 参数：无。
        # 返回值：带形状的字符串。
        return f"Tensor(shape=({self.rows}, {self.cols}))";


class Engine:
    def __init__(self, device_index=0):
        # 功能：初始化显卡、编译内核并缓存算子句柄。
        # 参数：device_index 是 AMD 显卡序号。
        # 返回值：可直接创建张量和调用算子的引擎。
        self._gpu = GpuContext().F_初始化(device_index);
        self._program = self._gpu.F_编译(AI_KERNELS);
        names = [
            "gemm_ex", "add_bias", "relu_fwd", "relu_bwd", "gelu_fwd", "gelu_bwd",
            "layernorm_fwd", "layernorm_bwd", "layernorm_param_grad", "bias_grad",
            "softmax_ce_fwd", "softmax_ce_bwd", "sgd_update", "adam_update", "fill_value",
            "softmax_mask_fwd", "softmax_mask_bwd", "copy_rect", "accum_rect",
            "axpy_values", "scale_values", "embedding_lookup", "embedding_backward",
            "sigmoid_fwd", "sigmoid_bwd", "tanh_fwd", "tanh_bwd", "multiply_values",
            "softmax_fwd", "mse_fwd", "mse_bwd", "bce_fwd", "bce_bwd",
            "sgd_momentum_update", "adamw_update", "sum_squares",
        ];
        self._kernels = {name: self._gpu.F_取内核(self._program, name) for name in names};

    @property
    def info(self):
        # 功能：读取设备信息。
        # 参数：无。
        # 返回值：PyAMDC 的 GpuInfo 快照。
        return self._gpu.F_信息();

    @staticmethod
    def list_devices():
        # 功能：列出本机 AMD 平台和显卡名称，方便挑选 device_index。
        # 参数：无。
        # 返回值：平台名和显卡名组成的二元组列表。
        return GpuContext.F_列出设备();

    def close(self):
        # 功能：释放显卡队列与上下文。
        # 参数：无。
        # 返回值：无。
        self._gpu.F_释放();

    def __enter__(self):
        # 功能：支持 with 管理引擎生命周期。
        # 参数：无。
        # 返回值：当前引擎。
        return self;

    def __exit__(self, exc_type, exc_value, traceback):
        # 功能：离开 with 时释放引擎。
        # 参数：异常上下文由 Python 传入。
        # 返回值：无。
        self.close();

    def _set_args(self, kernel_name, values):
        # 功能：按顺序设置一个内核的全部参数。
        # 参数：kernel_name 是内核名，values 是参数序列。
        # 返回值：无。
        kernel = self._kernels[kernel_name];
        for index, value in enumerate(values):
            self._gpu.F_设置参数(kernel, index, value.buf if isinstance(value, Tensor) else value);

    def _run(self, kernel_name, global_size, local_size=256):
        # 功能：启动一维内核，越界线程由内核内部挡掉。
        # 参数：kernel_name 是内核名，global_size 和 local_size 是启动尺寸。
        # 返回值：无。
        self._gpu.F_启动(self._kernels[kernel_name], global_size, local_size);

    def _run_2d(self, kernel_name, gx, gy, lx=V_分块尺寸, ly=V_分块尺寸):
        # 功能：把二维全局尺寸向上取整后启动内核。
        # 参数：gx、gy 是实际工作尺寸，lx、ly 是工作组尺寸。
        # 返回值：无。
        rounded_x = ((gx + lx - 1) // lx) * lx;
        rounded_y = ((gy + ly - 1) // ly) * ly;
        self._gpu.F_启动二维(self._kernels[kernel_name], rounded_x, rounded_y, lx, ly);

    def _allocate(self, rows, cols):
        # 功能：分配一块指定形状的显存张量。
        # 参数：rows 和 cols 必须为正整数。
        # 返回值：未初始化内容的张量。
        if rows <= 0 or cols <= 0:
            raise ValueError("张量行数和列数必须大于零。");
        return Tensor(self._gpu.F_分配显存(rows * cols * 4, CL_MEM_READ_WRITE), rows, cols);

    def zeros(self, rows, cols):
        # 功能：创建全零张量。
        # 参数：rows 和 cols 是形状。
        # 返回值：全零张量。
        result = self._allocate(rows, cols);
        self.fill(result, 0.0);
        return result;

    def from_host(self, values, rows, cols):
        # 功能：把主机浮点序列上传为新张量。
        # 参数：values 是浮点序列，长度必须等于 rows*cols。
        # 返回值：显存中的张量。
        if len(values) != rows * cols:
            raise ValueError("上传数据长度与 rows*cols 不一致。");
        result = self._allocate(rows, cols);
        self._gpu.F_上传(result.buf, array("f", values));
        return result;

    def to_host(self, tensor):
        # 功能：阻塞下载整个张量。
        # 参数：tensor 是待下载张量。
        # 返回值：Python 浮点列表。
        result = array("f");
        result.frombytes(self._gpu.F_下载(tensor.buf));
        return result.tolist();

    def fill(self, tensor, value):
        # 功能：把张量全部元素填为常数。
        # 参数：tensor 是目标张量，value 是浮点常数。
        # 返回值：无，原地修改。
        self._set_args("fill_value", [tensor, float(value), tensor.count()]);
        self._run("fill_value", tensor.count());

    def clone(self, tensor):
        # 功能：在显存内完整复制张量。
        # 参数：tensor 是源张量。
        # 返回值：形状和内容相同的新张量。
        result = self._allocate(tensor.rows, tensor.cols);
        rt.F_检查(rt.cl.clEnqueueCopyBuffer(
            self._gpu.F_队列(), tensor.buf.F_句柄(), result.buf.F_句柄(),
            0, 0, tensor.count() * 4, 0, None, None,
        ), "复制张量");
        return result;

    def _gemm(self, a, b, rows, cols, inner, trans_a, trans_b):
        # 功能：统一调度三种矩阵乘法。
        # 参数：a、b 是输入，rows、cols、inner 是输出和规约维度，trans 控制转置。
        # 返回值：矩阵乘积。
        result = self._allocate(rows, cols);
        self._set_args("gemm_ex", [a, b, result, rows, cols, inner, trans_a, trans_b]);
        self._run_2d("gemm_ex", cols, rows);
        return result;

    def matmul(self, a, b):
        # 功能：计算普通矩阵乘法。
        # 参数：a 为 MxK，b 为 KxN。
        # 返回值：MxN 张量。
        if a.cols != b.rows:
            raise ValueError("matmul 要求 A 的列数等于 B 的行数。");
        return self._gemm(a, b, a.rows, b.cols, a.cols, 0, 0);

    def matmul_tn(self, a, b):
        # 功能：计算 A 转置乘 B，常用于权重梯度。
        # 参数：a 为 KxM，b 为 KxN。
        # 返回值：MxN 张量。
        if a.rows != b.rows:
            raise ValueError("matmul_tn 要求两个输入的行数相同。");
        return self._gemm(a, b, a.cols, b.cols, a.rows, 1, 0);

    def matmul_nt(self, a, b):
        # 功能：计算 A 乘 B 转置，常用于输入梯度。
        # 参数：a 为 MxK，b 为 NxK。
        # 返回值：MxN 张量。
        if a.cols != b.cols:
            raise ValueError("matmul_nt 要求两个输入的列数相同。");
        return self._gemm(a, b, a.rows, b.rows, a.cols, 0, 1);

    def add_bias(self, tensor, bias):
        # 功能：对每一行加上同一个偏置向量。
        # 参数：tensor 是目标张量，bias 为 1x列数。
        # 返回值：无，原地修改。
        if bias.rows != 1 or bias.cols != tensor.cols:
            raise ValueError("add_bias 要求偏置形状为 1 x cols。");
        self._set_args("add_bias", [tensor, bias, tensor.rows, tensor.cols]);
        self._run_2d("add_bias", tensor.cols, tensor.rows);

    def relu(self, tensor):
        # 功能：原地执行 ReLU。
        # 参数：tensor 是目标张量。
        # 返回值：无。
        self._set_args("relu_fwd", [tensor, tensor.count()]);
        self._run("relu_fwd", tensor.count());

    def relu_backward(self, z, dz):
        # 功能：按 ReLU 导数筛选梯度。
        # 参数：z 是激活前值，dz 是梯度。
        # 返回值：无，原地修改 dz。
        self._set_args("relu_bwd", [z, dz, dz.count()]);
        self._run("relu_bwd", dz.count());

    def gelu(self, tensor):
        # 功能：原地执行精确 erf 版 GELU。
        # 参数：tensor 是目标张量。
        # 返回值：无。
        self._set_args("gelu_fwd", [tensor, tensor.count()]);
        self._run("gelu_fwd", tensor.count());

    def gelu_backward(self, z, dz):
        # 功能：按 GELU 导数修正梯度。
        # 参数：z 是激活前值，dz 是梯度。
        # 返回值：无，原地修改 dz。
        self._set_args("gelu_bwd", [z, dz, dz.count()]);
        self._run("gelu_bwd", dz.count());

    def bias_grad(self, grad):
        # 功能：沿行方向求和得到偏置梯度。
        # 参数：grad 为任意二维梯度。
        # 返回值：1x列数的新张量。
        result = self._allocate(1, grad.cols);
        self._set_args("bias_grad", [grad, result, grad.rows, grad.cols]);
        self._run("bias_grad", grad.cols, V_列工作组);
        return result;

    def layernorm_forward(self, x, gamma, beta, eps=1e-5):
        # 功能：逐行执行层归一化。
        # 参数：x 是输入，gamma 和 beta 为 1x列数，eps 防止除零。
        # 返回值：输出、每行均值、每行标准差倒数。
        if gamma.shape != (1, x.cols) or beta.shape != (1, x.cols):
            raise ValueError("LayerNorm 的 gamma 和 beta 必须是 1 x cols。");
        y = self._allocate(x.rows, x.cols);
        mean = self._allocate(x.rows, 1);
        inv_std = self._allocate(x.rows, 1);
        self._set_args("layernorm_fwd", [x, gamma, beta, y, mean, inv_std, x.cols, float(eps)]);
        self._run("layernorm_fwd", x.rows * V_行工作组, V_行工作组);
        return y, mean, inv_std;

    def layernorm_backward(self, x, gamma, dout, mean, inv_std, dgamma, dbeta):
        # 功能：计算层归一化的输入梯度，并累加参数梯度。
        # 参数：x、gamma、dout 与前向对应，mean 和 inv_std 来自前向缓存。
        # 返回值：输入梯度 dx，dgamma 和 dbeta 原地累加。
        dx = self._allocate(x.rows, x.cols);
        self._set_args("layernorm_bwd", [x, gamma, dout, mean, inv_std, dx, x.cols]);
        self._run("layernorm_bwd", x.rows * V_行工作组, V_行工作组);
        self._set_args("layernorm_param_grad", [x, dout, mean, inv_std, dgamma, dbeta, x.rows, x.cols]);
        self._run("layernorm_param_grad", x.cols, V_列工作组);
        return dx;

    def softmax_ce_forward(self, logits, targets):
        # 功能：融合计算 softmax 概率和逐行交叉熵。
        # 参数：logits 为行数x类别数，targets 为行数x1 的类别编号浮点张量。
        # 返回值：概率张量和每行损失。
        if targets.shape != (logits.rows, 1):
            raise ValueError("targets 必须是 rows x 1。");
        probs = self._allocate(logits.rows, logits.cols);
        losses = self._allocate(logits.rows, 1);
        self._set_args("softmax_ce_fwd", [logits, targets, probs, losses, logits.cols]);
        self._run("softmax_ce_fwd", logits.rows * V_行工作组, V_行工作组);
        return probs, losses;

    def softmax_ce_backward(self, probs, targets):
        # 功能：计算 softmax 交叉熵对 logits 的梯度。
        # 参数：probs 和 targets 来自前向。
        # 返回值：已除以行数的 logits 梯度。
        dlogits = self._allocate(probs.rows, probs.cols);
        self._set_args("softmax_ce_bwd", [probs, targets, dlogits, probs.cols, 1.0 / probs.rows]);
        self._run("softmax_ce_bwd", probs.rows * V_行工作组, V_行工作组);
        return dlogits;

    def softmax_attn(self, scores, scale):
        # 功能：带缩放和因果掩码的逐行 softmax。
        # 参数：scores 是分数矩阵，scale 是缩放系数。
        # 返回值：注意力概率。
        probs = self._allocate(scores.rows, scores.cols);
        self._set_args("softmax_mask_fwd", [scores, probs, scores.cols, float(scale)]);
        self._run("softmax_mask_fwd", scores.rows * V_行工作组, V_行工作组);
        return probs;

    def softmax_attn_backward(self, probs, dprobs, scale):
        # 功能：计算带掩码 softmax 的反向梯度。
        # 参数：probs 是前向概率，dprobs 是概率梯度，scale 与前向一致。
        # 返回值：分数梯度。
        ds = self._allocate(probs.rows, probs.cols);
        self._set_args("softmax_mask_bwd", [probs, dprobs, ds, probs.cols, float(scale)]);
        self._run("softmax_mask_bwd", probs.rows * V_行工作组, V_行工作组);
        return ds;

    def copy_rect(self, src, src_row, src_col, dst, dst_row, dst_col, rows, cols):
        # 功能：复制两个张量中的矩形区域。
        # 参数：源和目标坐标及矩形尺寸。
        # 返回值：无，原地修改 dst。
        if src_row + rows > src.rows or src_col + cols > src.cols:
            raise ValueError("矩形拷贝超出源张量范围。");
        if dst_row + rows > dst.rows or dst_col + cols > dst.cols:
            raise ValueError("矩形拷贝超出目标张量范围。");
        self._set_args("copy_rect", [
            src, src.cols, dst, dst.cols, src_row, src_col, dst_row, dst_col, rows, cols,
        ]);
        self._run_2d("copy_rect", cols, rows);

    def accum_rect(self, src, dst, dst_row, dst_col, rows, cols):
        # 功能：把源张量左上角矩形累加到目标区域。
        # 参数：src 是源块，dst 是目标，其余参数指定位置和尺寸。
        # 返回值：无，原地累加。
        self._set_args("accum_rect", [src, src.cols, dst, dst.cols, dst_row, dst_col, rows, cols]);
        self._run_2d("accum_rect", cols, rows);

    def axpy(self, a, b, alpha=1.0):
        # 功能：逐元素计算 a += alpha*b。
        # 参数：a 和 b 形状必须一致，alpha 是系数。
        # 返回值：无，原地修改 a。
        if a.count() != b.count():
            raise ValueError("axpy 要求两个张量大小一致。");
        self._set_args("axpy_values", [a, b, float(alpha), a.count()]);
        self._run("axpy_values", a.count());

    def scale(self, tensor, alpha):
        # 功能：逐元素乘系数。
        # 参数：tensor 是目标，alpha 是系数。
        # 返回值：无，原地修改。
        self._set_args("scale_values", [tensor, float(alpha), tensor.count()]);
        self._run("scale_values", tensor.count());

    def index_select(self, table, indices):
        # 功能：按编号查词嵌入表。
        # 参数：table 为嵌入项x维度，indices 为 N x K。
        # 返回值：N x (K*维度) 的嵌入张量。
        result = self._allocate(indices.rows, indices.cols * table.cols);
        self._set_args("embedding_lookup", [table, indices, result, indices.rows, indices.cols, table.cols]);
        self._run_2d("embedding_lookup", result.cols, result.rows);
        return result;

    def index_select_backward(self, table_grad, indices, grad):
        # 功能：把嵌入梯度按编号散射回嵌入表梯度。
        # 参数：table_grad 会被原地累加，indices 和 grad 与前向对应。
        # 返回值：无。
        expected = indices.rows * indices.cols * table_grad.cols;
        if grad.count() != expected:
            raise ValueError("嵌入梯度大小与索引窗口不匹配。");
        self._set_args("embedding_backward", [
            table_grad, indices, grad, indices.rows, indices.cols, table_grad.cols,
        ]);
        self._run_2d("embedding_backward", indices.cols * table_grad.cols, indices.rows);

    def sgd_update(self, param, grad, lr):
        # 功能：执行一次随机梯度下降更新。
        # 参数：param 和 grad 同形，lr 是学习率。
        # 返回值：无，原地更新 param。
        self._set_args("sgd_update", [param, grad, float(lr), param.count()]);
        self._run("sgd_update", param.count());

    def adam_update(self, param, grad, moment, velocity, lr, step):
        # 功能：执行一次 Adam 更新。
        # 参数：四个张量同形，lr 是学习率，step 从一开始。
        # 返回值：无，原地更新参数和优化器状态。
        if step < 1:
            raise ValueError("Adam 的步数必须从 1 开始。");
        bias_corr1 = 1.0 - 0.9 ** step;
        bias_corr2 = 1.0 - 0.999 ** step;
        self._set_args("adam_update", [
            param, grad, moment, velocity, float(lr), float(bias_corr1), float(bias_corr2), param.count(),
        ]);
        self._run("adam_update", param.count());

    def sigmoid(self, tensor):
        # 功能：原地执行 Sigmoid。
        # 参数：tensor 是目标张量。
        # 返回值：无。
        self._set_args("sigmoid_fwd", [tensor, tensor.count()]);
        self._run("sigmoid_fwd", tensor.count());

    def sigmoid_backward(self, y, dy):
        # 功能：按 Sigmoid 导数修正梯度。
        # 参数：y 是前向输出，dy 是输出梯度。
        # 返回值：无，原地修改 dy。
        self._set_args("sigmoid_bwd", [y, dy, dy.count()]);
        self._run("sigmoid_bwd", dy.count());

    def tanh(self, tensor):
        # 功能：原地执行双曲正切。
        # 参数：tensor 是目标张量。
        # 返回值：无。
        self._set_args("tanh_fwd", [tensor, tensor.count()]);
        self._run("tanh_fwd", tensor.count());

    def tanh_backward(self, y, dy):
        # 功能：按双曲正切导数修正梯度。
        # 参数：y 是前向输出，dy 是输出梯度。
        # 返回值：无，原地修改 dy。
        self._set_args("tanh_bwd", [y, dy, dy.count()]);
        self._run("tanh_bwd", dy.count());

    def multiply(self, a, b):
        # 功能：逐元素计算 a *= b。
        # 参数：a 和 b 必须具有相同元素数。
        # 返回值：无，原地修改 a。
        if a.count() != b.count():
            raise ValueError("multiply 要求两个张量大小一致。");
        self._set_args("multiply_values", [a, b, a.count()]);
        self._run("multiply_values", a.count());

    def softmax_forward(self, x):
        # 功能：对每一行执行数值稳定的 softmax。
        # 参数：x 是二维输入。
        # 返回值：同形状概率张量。
        probs = self._allocate(x.rows, x.cols);
        self._set_args("softmax_fwd", [x, probs, x.cols]);
        self._run("softmax_fwd", x.rows * V_行工作组, V_行工作组);
        return probs;

    def softmax_backward(self, probs, dprobs):
        # 功能：计算普通 softmax 的输入梯度。
        # 参数：probs 是前向概率，dprobs 是概率梯度。
        # 返回值：输入梯度。
        result = self._allocate(probs.rows, probs.cols);
        self._set_args("softmax_mask_bwd", [probs, dprobs, result, probs.cols, 1.0]);
        self._run("softmax_mask_bwd", probs.rows * V_行工作组, V_行工作组);
        return result;

    def mse_forward(self, pred, target):
        # 功能：计算逐元素均方误差。
        # 参数：pred 和 target 必须同形。
        # 返回值：同形状的平方误差张量。
        if pred.count() != target.count():
            raise ValueError("MSE 要求预测和目标大小一致。");
        losses = self._allocate(pred.rows, pred.cols);
        self._set_args("mse_fwd", [pred, target, losses, pred.count()]);
        self._run("mse_fwd", pred.count());
        return losses;

    def mse_backward(self, pred, target):
        # 功能：计算平均均方误差对预测的梯度。
        # 参数：pred 和 target 与损失前向一致。
        # 返回值：同形状梯度。
        grad = self._allocate(pred.rows, pred.cols);
        self._set_args("mse_bwd", [pred, target, grad, pred.count()]);
        self._run("mse_bwd", pred.count());
        return grad;

    def bce_forward(self, pred, target):
        # 功能：计算逐元素二元交叉熵。
        # 参数：pred 是概率，target 是零一目标。
        # 返回值：同形状损失张量。
        if pred.count() != target.count():
            raise ValueError("BCE 要求预测和目标大小一致。");
        losses = self._allocate(pred.rows, pred.cols);
        self._set_args("bce_fwd", [pred, target, losses, pred.count()]);
        self._run("bce_fwd", pred.count());
        return losses;

    def bce_backward(self, pred, target):
        # 功能：计算平均二元交叉熵对概率的梯度。
        # 参数：pred 和 target 与损失前向一致。
        # 返回值：同形状梯度。
        grad = self._allocate(pred.rows, pred.cols);
        self._set_args("bce_bwd", [pred, target, grad, pred.count()]);
        self._run("bce_bwd", pred.count());
        return grad;

    def sgd_momentum_update(self, param, grad, velocity, lr, momentum, weight_decay=0.0):
        # 功能：执行带动量和 L2 衰减的 SGD 更新。
        # 参数：三个张量同形，lr 是学习率，momentum 是动量系数。
        # 返回值：无，原地更新参数和速度。
        self._set_args("sgd_momentum_update", [
            param, grad, velocity, float(lr), float(momentum), float(weight_decay), param.count(),
        ]);
        self._run("sgd_momentum_update", param.count());

    def adamw_update(self, param, grad, moment, velocity, lr, step, weight_decay=0.01):
        # 功能：执行解耦权重衰减的 AdamW 更新。
        # 参数：四个张量同形，step 从一开始，weight_decay 是衰减系数。
        # 返回值：无，原地更新参数和优化器状态。
        if step < 1:
            raise ValueError("AdamW 的步数必须从 1 开始。");
        bias_corr1 = 1.0 - 0.9 ** step;
        bias_corr2 = 1.0 - 0.999 ** step;
        self._set_args("adamw_update", [
            param, grad, moment, velocity, float(lr), float(weight_decay),
            float(bias_corr1), float(bias_corr2), param.count(),
        ]);
        self._run("adamw_update", param.count());

    def sum_squares(self, tensor):
        # 功能：在显卡上求张量元素平方和。
        # 参数：tensor 是输入张量。
        # 返回值：Python 浮点数。
        result = self._allocate(1, 1);
        self._set_args("sum_squares", [tensor, result, tensor.count()]);
        self._run("sum_squares", V_行工作组, V_行工作组);
        return self.to_host(result)[0];

    def finish(self):
        # 功能：等待当前队列全部任务完成。
        # 参数：无。
        # 返回值：无。
        self._gpu.F_同步();
