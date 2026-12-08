"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine — assembled scaffold.
This updates live as you solve each step.
"""

import numpy as np

# ── Step 001  prod ──
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    product = 1
    for i in range(len(shape)):
        product *= shape[i]

    return product
    pass

# ── Step 002  argsort ──
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    temp = []
    temp1 = []

    sorte = sorted(values)

    for i, num in enumerate(sorte):
        idx = values.index(num)

        while idx in temp1:
            idx += 1

        temp.append(idx)
        temp1.append(idx)
        
    return temp
    pass

# ── Step 003  make_op_enums ──
from enum import Enum,auto
def make_op_enums():
    # TODO: create four enum classes naming every supported operation kind
    class UnaryOps(Enum):
        NEG = auto()
        RELU = auto()
        LOG = auto()
        EXP = auto()
        SQRT = auto()
        SIGMOID = auto()

    class BinaryOps(Enum):
        ADD = auto()
        SUB = auto()
        MUL = auto()
        DIV = auto()
        CMPLT = auto()
        MAX = auto()
    class ReduceOps(Enum):
        SUM = auto()
        MAX = auto()

    class MovementOps(Enum):
        RESHAPE = auto()
        EXPAND = auto()
        PERMUTE = auto()
    return UnaryOps,BinaryOps,ReduceOps,MovementOps   
    pass

# ── Step 004  LazyBuffer ──
# import numpy as np
# class LazyBuffer:
#     def __init__(self, np_array):
#         # TODO: wrap np_array as an ndarray and expose shape and dtype
#         self._np = np.array(np_array)
#         self.shape = self._np.shape
#         self.dtype = self._np.dtype


#     def __repr__(self):
#         arr = self._np
#         if arr.ndim == 0:
#             return str(float(arr))
#         return str(arr.tolist())  
#     # @property
#     # def shape(self):
#     #     return self._np.shape

#     # @property
#     # def dtype(self):
#     #     return self._np.dtype

#     # def __repr__(self):
#     #     # Show the underlying numpy array instead of object address
#     #     return f"{self._np}"
import numpy as np

class LazyBuffer:
    def __init__(self, np_array):
        self._np = np.asarray(np_array)
        self.shape = self._np.shape
        self.dtype = self._np.dtype

    def __array__(self, dtype=None):
        if dtype is None:
            return self._np
        return self._np.astype(dtype)

    def __repr__(self):
        return repr(self._np)

# ── Step 005  lazybuffer_const ──
import numpy as np
def const(value, shape):
    # TODO: Create a new LazyBuffer of the given shape filled with a constant value.

    zero = np.zeros(shape,dtype=np.float32)
    zero += value

    return LazyBuffer(zero)
    pass
LazyBuffer.const = staticmethod(const)

# ── Step 006  rand ──
import random
import numpy as np

def rand(shape, seed=None):
    # TODO: return a LazyBuffer of uniform random floats in [0, 1) with given shape
    rng = np.random.default_rng(seed) # for reproducability
    result = rng.random(shape, dtype=np.float32)

    return LazyBuffer(result)
    pass

# ── Step 007  lazybuffer_unary_e ──
import numpy as np
def e(self, op):
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    
    op = getattr(op, "name", op) # target_object, attribute_name
    
    if op == "NEG":
        return LazyBuffer(-self._np)
    elif op == "RELU":
        return LazyBuffer(np.maximum(self._np, 0))
    elif op == "LOG":
        return LazyBuffer(np.log(self._np))
    elif op == "EXP":
        return LazyBuffer(np.exp(self._np))
    elif op == "SQRT":
        return LazyBuffer(np.sqrt(self._np))
    elif op == "SIGMOID":
        return LazyBuffer(1 / (1 + np.exp(-self._np)))
   
    pass

LazyBuffer.e = e

# ── Step 008  lazybuffer_binary_e ──
import numpy as np
def lazybuffer_binary_e(self, op, other):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    op = getattr(op, "name", op) 

    if op == "ADD":
        result = self._np + other._np
    elif op == "SUB":
        result = self._np - other._np
    elif op == "MUL":
        result = self._np * other._np
    elif op == "DIV":
        result = self._np / other._np
    elif op == "CMPLT":
        result = (self._np < other._np).astype(np.float32)
    elif op == "MAX":
        result = np.maximum(self._np,other._np)

    return LazyBuffer(result)
        
LazyBuffer.binary_e = lazybuffer_binary_e

# ── Step 009  lazybuffer_r ──
import numpy as np
def r(self, op, axis):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
    op = getattr(op, "name", op)
    if op == "SUM":
        result = np.sum(self._np,axis = axis,keepdims = True)
    elif op == "MAX":
        result = np.max(self._np, axis = axis, keepdims = True)

    return LazyBuffer(result)
    pass
LazyBuffer.r = r

# ── Step 010  lazybuffer_reshape ──
import numpy as np
def reshape(self, new_shape):
    # TODO: return a new LazyBuffer with the array reshaped to new_shape
    # self._np = np.array(self._np)
    result = np.reshape(self._np,new_shape)
    return LazyBuffer(result)
    pass

LazyBuffer.reshape = reshape

# ── Step 011  lazybuffer_expand ──
# import numpy as np
# def expand(self, new_shape):
#     # TODO: broadcast this buffer's size-1 dims out to new_shape
#     return LazyBuffer(np.broadcast_to(self._np,new_shape))
#     pass

# LazyBuffer.reshape = reshape
def expand(self, new_shape):
    return LazyBuffer(
        np.broadcast_to(self._np, new_shape)
    )

LazyBuffer.expand = expand

# ── Step 012  lazybuffer_permute ──
import numpy as np
def permute(self, order):
    # TODO: return a new LazyBuffer with axes reordered according to order
    return LazyBuffer(np.transpose(self._np,order))
    pass

LazyBuffer.permute = permute

# ── Step 013  Function ──
class Function:
    def __init__(self, *tensors):
        # TODO: record needs_input_grad, requires_grad, and parents for backprop
        temp = []
        temp2 = []
        for tensor in tensors:
            temp.append(tensor.requires_grad)
            if tensor.requires_grad:
                temp2.append(tensor)
        
        if True in temp:
            self.requires_grad = True
        elif None in temp:
            self.requires_grad = None
        else:
            self.requires_grad = False

        self.needs_input_grad = temp

        if temp2:
            self.parents = temp2

# ── Step 014  function_forward_backward_stubs ──
def function_forward_backward_stubs():
    # TODO: attach forward and backward stubs to Function that raise NotImplementedError
    def forward(self,*args,**kwargs):
        raise NotImplementedError
    def backward(self,*args,**kwargs):
        raise NotImplementedError

    Function.forward = forward
    Function.backward = backward
    pass

# ── Step 015  apply ──
# @classmethod
# def apply(cls, *tensors, **kwargs):
#     # TODO: instantiate the Function, run forward on input buffers, return a linked Tensor
#     # *tensors allow any number of input from the tuple
#     # **kwargs is for the usage of the hyperparameter
#     # classmethod doesnt need an object
#     # Create function object
#     ctx = cls()

#     #Extract raw data from tensors
#     inputs = [t.lazydata for t in tensors]

#     #Run forward pass
#     output = ctx.forward(*inputs , **kwargs)

#     # Check if input needs gradient
#     requires_grad = any(t.requires_grad for t in tensors)

#     # Wrap out in tensors
#     result = Tensor(output, requires_grad=requires_grad)

#     # Link back to function if needed
#     if requires_grad:
#         result._ctx = ctx

#     return result   

# Function.apply = apply

class MockBuf:
    def __init__(self, values):
        self.values = values


class Tensor:
    def __init__(self, data, requires_grad=False):
        self.lazydata = data
        self.requires_grad = requires_grad
        self._ctx = None
        self.grad = None   


class Function:
    def forward(self, *inputs, **kwargs):
        raise NotImplementedError

    def __init__(self, *tensors):
        self.parents = list(tensors)
        self.needs_input_grad = [t.requires_grad for t in tensors]
        self.requires_grad = any(self.needs_input_grad)


@classmethod
def apply(cls, *tensors, **kwargs):
    ctx = cls(*tensors)

    inputs = [t.lazydata for t in tensors]

    output = ctx.forward(*inputs, **kwargs)

    requires_grad = any(t.requires_grad for t in tensors)

    if isinstance(output, LazyBuffer):
        result = tensor_from_data(output, requires_grad=requires_grad)
    else:
        result = Tensor(output, requires_grad=requires_grad)

    if requires_grad:
        result._ctx = ctx

    return result


Function.apply = apply


# -------------------------
# Correct operation classes
# -------------------------
class AddConst(Function):
    def forward(self, x_buf, c=0.0):
        return MockBuf([v + c for v in x_buf.values])


class MockAdd(Function):
    def forward(self, x_buf, y_buf):
        return MockBuf([a + b for a, b in zip(x_buf.values, y_buf.values)])

# ── Step 016  Neg ──
class Neg(Function):
    def forward(self, x):
        # TODO: return a LazyBuffer holding the elementwise negation of x
        return LazyBuffer(-x._np)
        pass


    def backward(self, grad_output):
        # TODO: return the negated incoming gradient
        return LazyBuffer(-grad_output._np)
        pass

# ── Step 017  Relu ──
import numpy as np
class Relu(Function):
    def forward(self, x):
        # TODO: apply the rectified linear unit to lazy buffer x and cache the result
        self.x = x
        # result = []

        # for v in x._np:
        #     result.append(max(0,v))
        # return LazyBuffer(result)
        return LazyBuffer(np.maximum(0, x._np))
        pass

    def backward(self, grad_output):
        # TODO: route the upstream gradient only through positions that were positive
        # result = []

        # for x_val,g in zip(self.x._np, grad_output._np):
        #     if x_val > 0:
        #         result.append(g)
        #     else:
        #         result.append(0.0)

        # return LazyBuffer(result)
        mask = (self.x._np > 0).astype(np.float32)
        return LazyBuffer(grad_output._np * mask)
        pass

# ── Step 018  Log ──
import numpy as np
class Log(Function):
    def forward(self, x):
        # TODO: return the natural log of x and save x for backward
        self.x = x
        
        return LazyBuffer(np.log(x._np))
        pass

    def backward(self, grad_output):
        # TODO: return the gradient of log with respect to its input
        return LazyBuffer(grad_output._np / self.x._np)
        pass

# ── Step 019  Exp ──
import numpy as np
class Exp(Function):
    def forward(self, x):
        # TODO: compute the elementwise exponential and keep what backward needs
        self.x = x
        return LazyBuffer(np.exp(x._np))
        pass

    def backward(self, grad_output):
        # TODO: turn the upstream gradient into the gradient w.r.t. the input
        return LazyBuffer(grad_output._np * np.exp(self.x._np))
        pass

# ── Step 020  Sqrt ──
import numpy as np
class Sqrt(Function):
    def forward(self, x):
        # TODO: compute the elementwise square root and cache it for backward
        self.x = x
        return LazyBuffer(np.sqrt(x._np))
        pass

    def backward(self, grad_output):
        return LazyBuffer(
            grad_output._np / (2 * np.sqrt(self.x._np)))
        pass

# ── Step 021  Sigmoid ──
class Sigmoid(Function):
    def forward(self, x):
        # TODO: return the elementwise logistic activation of LazyBuffer x
        self.out = (1 / (1 + np.exp(-x._np)))
        return LazyBuffer(self.out)
        

    def backward(self, grad_output):
        # TODO: return grad_output times the sigmoid derivative
        return LazyBuffer(
            grad_output._np * 
            self.out *
            (1.0 - self.out))

# ── Step 022  Add ──
class Add(Function):
    def forward(self, x, y):
        # TODO: return the elementwise sum of LazyBuffers x and y
        
        return LazyBuffer(x._np + y._np)
        pass

    def backward(self, grad_output):
        # TODO: route grad_output to each input that requires a gradient
        grad_x = LazyBuffer(grad_output._np) if self.needs_input_grad[0] else None
        grad_y = LazyBuffer(grad_output._np) if self.needs_input_grad[1] else None
        return grad_x, grad_y
        pass

# ── Step 023  Sub ──
class Sub(Function):
    def forward(self, x, y):
        # TODO: return the elementwise difference x - y as a LazyBuffer
        return LazyBuffer(x._np - y._np)
        pass

    def backward(self, grad_output):
        # TODO: return gradients for x and y (None where grad is not needed)
        grad_x = LazyBuffer(grad_output._np) if self.needs_input_grad[0] else None
        grad_y = LazyBuffer(-grad_output._np) if self.needs_input_grad[1] else None
        return grad_x, grad_y
        pass

# ── Step 024  Mul ──
class Mul(Function):
    def forward(self, x, y):
        # TODO: compute the elementwise product and save what backward needs
        self.x = x
        self.y = y
        return LazyBuffer(x._np * y._np)
        pass

    def backward(self, grad_output):
        # TODO: return the gradient w.r.t. each input (None if not needed)
        grad_x = LazyBuffer(self.y._np * grad_output._np) if self.needs_input_grad[0] else None
        grad_y = LazyBuffer(grad_output._np * self.x._np) if self.needs_input_grad[1] else None
        return grad_x ,grad_y
        pass

# ── Step 025  Div ──
class Div(Function):
    def forward(self, x, y):
        # TODO: divide LazyBuffer x by y and cache inputs for backward
        self.x = x
        self.y = y
        return LazyBuffer(x._np / y._np)
        pass

    def backward(self, grad_output):
        # TODO: return gradients w.r.t. x and y via the quotient rule
        grad_x = LazyBuffer(grad_output._np / self.y._np) if self.needs_input_grad[0] else None
        grad_y = LazyBuffer(-grad_output._np * ((self.x._np) / (self.y._np)**2)) if self.needs_input_grad[1] else None
        return grad_x, grad_y
        pass

# ── Step 026  sum_function_forward ──
class Sum(Function):
    def forward(self, x, axis):
        # TODO: Reduce x with ReduceOps.SUM over axis (keepdims) and cache shape/axis.
        self.axis = axis
        self.input_shape = x.shape
        add = np.sum(x._np,axis = self.axis,keepdims = True)
        # add = np.reshape(add, x.shape)
        return LazyBuffer(add)
        pass

# ── Step 027  sum_function_backward ──
def backward(self, grad_output):
    # TODO: broadcast the summed gradient back to the original input shape
    self.grad_output = grad_output
    # add = np.sum(self.grad_output._np,keepdims=True)
    # self.input_shape = grad_output.shape
    # add = grad_output._np
    return LazyBuffer(np.broadcast_to(grad_output._np,self.input_shape))
    pass

# ── Step 028  max_function_forward ──
class Max(Function):
    def forward(self, x, axis):
        # TODO: reduce x with the MAX reduce op along axis and cache for backward
        self.axis = axis
        maxi = np.max(x._np,axis=self.axis,keepdims=True)
        self.ret = LazyBuffer(maxi)
        return self.ret
        pass

# ── Step 029  max_function_backward ──
class Max:
    def forward(self, x, axis):
        # TODO: route grad_output back to the input elements that were the maximum 
        # Store input and axis for backward
        self.x = x
        self.axis = axis
        # Compute max along axis, keep dims
        self.ret = LazyBuffer(np.max(x._np, axis=axis, keepdims=True))
        return self.ret

    def backward(self, grad_output):
        x = self.x._np
        ret = self.ret._np
        grad = grad_output._np

        # Broadcast ret and grad to input shape
        ret_expanded = np.broadcast_to(ret, x.shape)
        grad_expanded = np.broadcast_to(grad, x.shape)

        # Mask of max positions
        mask = (x == ret_expanded).astype(np.float32)

        # Count ties per slice
        count = np.sum(mask, axis=self.axis, keepdims=True)
        count_expanded = np.broadcast_to(count, x.shape)

        # Distribute gradient
        grad_input = mask * (grad_expanded / count_expanded)

        return LazyBuffer(grad_input)


# Attach backward explicitly
Max.backward = Max.backward

# ── Step 030  Reshape ──
class Reshape(Function):
    def forward(self, x, shape):
        # TODO: cache the input shape and return x reshaped to shape
        self.x = x
        self.input_shape = x.shape
        reshape = np.reshape(x._np, shape)
        return LazyBuffer(reshape)
        pass

    def backward(self, grad_output):
        # TODO: reshape the gradient back to the cached input shape
        self.grad_output = grad_output
        backward = np.reshape(self.grad_output._np,self.input_shape)
        return LazyBuffer(backward)
        pass

# ── Step 031  expand_function_forward ──
def expand_function_forward(ctx, x, shape):
    # TODO: cache x.shape on ctx, then broadcast x to the target shape
    ctx.input_shape = x.shape
    return LazyBuffer(np.broadcast_to(x._np,shape))
    pass

# ── Step 032  expand_function_backward ──
def expand_function_backward(ctx, grad_output):
    # TODO: Sum grad_output over the broadcast axes back to ctx.input_shape...
    add = grad_output._np

    while len(add.shape) > len(ctx.input_shape):
        add = np.sum(add, axis = 0)

    for i in range(len(ctx.input_shape)):
        if ctx.input_shape[i] == 1:
            add = np.sum(add, axis = i,keepdims=True)

    add = np.reshape(add, ctx.input_shape) 
    return LazyBuffer(add)
    pass

# ── Step 033  permute_function_forward_backward ──
def permute_function_forward_backward():
    # TODO: return (forward, backward); forward reorders axes, backward inverts the order
    def forward(ctx, x, order):
        ctx.order = order
        return LazyBuffer(np.transpose(x._np, order))

    def backward(ctx, grad_output):
        inv = np.argsort(ctx.order)
        return LazyBuffer(np.transpose(grad_output._np,inv))

    return forward, backward

# ── Step 034  Tensor ──
# class Tensor:
#     def __init__(self, data, requires_grad=False,_ctx=None):
#         # TODO: wrap data in a LazyBuffer and store grad/ctx bookkeeping
#         # ctx.inpute_shape = grad_input.shape
#         # self.lazydata = data
#         if isinstance(data, LazyBuffer):
#             self.data = data
#         else:
#             arr = np.asarray(data, dtype=np.float32)
#             self.data = LazyBuffer(arr)

#         self.lazydata = self.data
#         self.requires_grad = requires_grad 
#         self.grad = None
#         self._ctx = _ctx

#     @property
#     def shape(self):
#         return self.data.shape
#         pass

#     @property
#     def dtype(self):
#         return self.data.dtype
#         pass

#     def numpy(self):
#         if isinstance(self.data, LazyBuffer):
#             return self.data._np.copy()
#         else:
#             return np.asarray(self.data, dtype=np.float32)
#     def __repr__(self):
#         # Show the underlying numpy array instead of LazyBuffer object address
#         return f"{self.numpy()}"
class Tensor:
    def __init__(self, data, requires_grad=False, _ctx=None):
        if isinstance(data, LazyBuffer):
            self.lazydata = data
        else:
            self.lazydata = LazyBuffer(
                np.asarray(data, dtype=np.float32)
            )

        self.data = self.lazydata
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = _ctx

    @property
    def shape(self):
        return self.lazydata.shape

    @property
    def dtype(self):
        return self.lazydata.dtype

    def numpy(self):
        return np.round(self.lazydata._np.copy(), 4)

    def __repr__(self):
        return repr(self.lazydata._np)

# ── Step 035  tensor_from_data ──
# def tensor_from_data(data, requires_grad=False):
#     # TODO: wrap a number, list, or numpy array in a LazyBuffer held by a Tensor
#     if isinstance(data, LazyBuffer):
#         buf = data
#     else:
#         buf = LazyBuffer(np.asarray(data,dtype = np.float32))

#     return Tensor(buf, requires_grad=requires_grad)    
#     pass
def tensor_from_data(data, requires_grad=False):

    if isinstance(data, LazyBuffer):
        buf = data
    else:
        buf = LazyBuffer(np.asarray(data,dtype=np.float32))

    return Tensor(buf, requires_grad=requires_grad)

# ── Step 036  tensor_creation_helpers ──
def tensor_creation_helpers():
    # TODO: return (zeros_fn, ones_fn, full_fn) building constant-filled Tensors
    def full_fn(shape, value):
        arr = np.full(shape, value, dtype=np.float32)
        return Tensor(LazyBuffer(arr))

    def zeros_fn(shape):
        return full_fn(shape, 0.0)

    def ones_fn(shape):
        return full_fn(shape, 1.0)

    return zeros_fn, ones_fn, full_fn
    pass

# ── Step 037  tensor_randn ──
def tensor_randn(shape, seed=None, requires_grad=False):
    # TODO: Create a Tensor of standard-normal samples for the given shape.
    rng = np.random.RandomState(seed)
    u1, u2 = rng.rand(2 , *shape)
    u1 = np.clip(u1, 1e-12,1.0)

    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    z = z.astype(np.float32)

    return Tensor(LazyBuffer(z),requires_grad=requires_grad)
    pass

# ── Step 038  build_topological_order ──
def build_topological_order(tensor):
    # TODO: DFS over each node's _ctx.parents, append a node after its parents
    visited = set()
    order = []
    
    def dfs(node):
        visited.add(id(node))
        if node._ctx is not None:
            for p in node._ctx.parents:
                if id(p) not in visited:
                    dfs(p)

        order.append(node)
    dfs(tensor)
    return order
    pass

# ── Step 039  tensor_backward ──
def tensor_backward(tensor):
    # TODO: seed root grad with ones, run each backward in reverse topo order
    tensor.grad = Tensor(LazyBuffer(np.ones(tensor.shape,dtype=np.float32)))

    order = build_topological_order(tensor)

    order = reversed(order)

    for node in order:
        if node._ctx is None or node.grad is None:
            continue

        grads = node._ctx.backward(node.grad.data)
        if not isinstance(grads, (tuple, list)):
            grads = (grads,)

        for parent, g in zip(node._ctx.parents,grads):
            if g is None or not parent.requires_grad:
                continue
            
            if parent.grad is None:
                parent.grad = Tensor(g)
            else:
                parent.grad = Tensor(LazyBuffer(parent.grad.data._np + g._np))
    pass

# ── Step 040  bind_unary_tensor_methods ──
def bind_unary_tensor_methods():
    # TODO: map neg/relu/log/exp/sqrt/sigmoid names to callables using function_apply
    def _make(F):
        def method(t):
            return F.apply(t)
        return method

    methods ={
        'neg': _make(Neg),
        'relu': _make(Relu),
        'log': _make(Log),
        'exp': _make(Exp),
        'sqrt': _make(Sqrt),
        'sigmoid': _make(Sigmoid)
    }

    return methods
    
unary = bind_unary_tensor_methods()
for name, fn in unary.items():
    setattr(Tensor, name, fn)

# ── Step 041  broadcasted ──
# def broadcasted(x, y):
#     # TODO: align two tensors to one common shape so an elementwise op can run
#     bx, by = np.broadcast_arrays(
#         x.data._np,
#         y.data._np
#     )

#     return Tensor(bx), Tensor(by)
#     pass
def broadcasted(x, y):
    def get_np(t):
        if isinstance(t, Tensor):
            return t.numpy()
        elif isinstance(t, LazyBuffer):
            return t._np
        else:
            return np.asarray(t, dtype=np.float32)

    bx, by = np.broadcast_arrays(
        get_np(x),
        get_np(y)
    )

    return (
        tensor_from_data(bx.astype(np.float32)),
        tensor_from_data(by.astype(np.float32))
    )

# ── Step 042  bind_binary_tensor_methods ──
def bind_binary_tensor_methods():
    # TODO: attach broadcasting add/sub/mul/div methods onto the Tensor class
    def add(self, other):
        x , y = broadcasted(self, other)
        return Add.apply(x, y)
    Tensor.add = add
    Tensor.__add__ = add

    def sub(self, other):
        x, y = broadcasted(self, other)
        return Sub.apply(x, y)
    Tensor.sub = sub
    Tensor.__sub__ = sub

    def mul(self, other):
        x, y = broadcasted(self, other)
        return Mul.apply(x, y)
    Tensor.mul = mul
    Tensor.__mul__ = mul

    def div(self, other):
        x , y = broadcasted(self, other)
        return Div.apply(x, y)
    Tensor.div = div
    Tensor.__truediv__ = div

# ── Step 043  bind_movement_tensor_methods ──
def bind_movement_tensor_methods():
    # TODO: return reshape/expand/permute methods that call function_apply on movement Functions
    Expand = type('Expand',(Function,), {
        'forward': expand_function_forward,
        'backward': expand_function_backward
    })

    fwd, bwd = permute_function_forward_backward()
    Permute = type('Permute',(Function,), {
        'forward': fwd,
        'backward': bwd 
    })

    # Helper function to wrap LazyBuffer to tensor
    def _wrap(out):
        t = Tensor.__new__(Tensor)
        t.lazydata = out
        t.requires_grad = False
        t.grad = None
        return t

    def reshape(self, shape):
        ctx = object.__new__(Reshape)
        out = ctx.forward(self.lazydata, shape=tuple(shape))
        return _wrap(out)

    def expand(self, shape):
        ctx = object.__new__(Expand)
        out = ctx.forward(self.lazydata, shape=tuple(shape))
        return _wrap(out)

    def permute(self, order):
        ctx = object.__new__(Permute)
        out = ctx.forward(self.lazydata, order=tuple(order))
        return _wrap(out)
      
    return {
        'reshape': reshape,
        'expand' : expand,
        'permute' : permute
    }
def bind_binary_tensor_methods():
    # Binary operator: multiplication
    def mul(self, other):
        return Mul.apply(self, other)   # Mul is a Function subclass
    return {"__mul__": mul}

movement_methods = bind_movement_tensor_methods()
Tensor.reshape = movement_methods['reshape']
Tensor.expand = movement_methods['expand']
Tensor.permute = movement_methods['permute']

binary_methods = bind_binary_tensor_methods()
Tensor.__mul__ = binary_methods["__mul__"]
Tensor.__sub__ = lambda self, other: Sub.apply(*broadcasted(self, other))
Tensor.__truediv__ = lambda self, other: Div.apply(*broadcasted(self, other))
Tensor.__add__ = lambda self, other: Add.apply(*broadcasted(self, other))
Tensor.exp = lambda self: Exp.apply(self)

# ── Step 044  bind_reduce_tensor_methods ──
def bind_reduce_tensor_methods():
    # TODO: attach sum and max reduction methods to the Tensor class
    def _axes(ndim, axis):
        if axis is None:
            return tuple(range(ndim))  # reduce over all axes
        elif isinstance(axis, int):
            return (axis % ndim,)       # normalize negative axis
        elif isinstance(axis,tuple):
            return tuple(a % ndim for a in axis) # normalize each
        
    # Helper: extract underlying numpy array from a Tensor
    def _np(self):
        if hasattr(self,"lazydata") and hasattr(self.lazydata,"_np"):
            return self.lazydata._np
        elif hasattr(self, "data"):
            return self.data
        else:
            return np.array(self)
        
    # Sum reduction
    def sum(self, axis = None, keepdim = False):
        arr = _np(self)
        axes = _axes(arr.ndim, axis)
        result = np.sum(arr,axis=axes, keepdims=keepdim)
        return tensor_from_data(result.tolist())
     # Max reduction
    def max(self, axis = None, keepdim = False):
        arr = _np(self)
        axes = _axes(arr.ndim, axis)
        result = np.max(arr,axis=axis, keepdims=keepdim)
        return tensor_from_data(result.tolist())
    # Attach methods to Tensor class
    Tensor.sum = sum
    Tensor.max = max


bind_reduce_tensor_methods()
unary = bind_unary_tensor_methods()
for name, fn in unary.items():
    setattr(Tensor, name, fn)

# ── Step 045  tensor_mean ──
def tensor_mean(x, axis=None, keepdim=False):
    # TODO: sum x over axis then divide by the number of reduced elements
    # arr = _to_np(x)
    # out = arr.mean(axis=axis, keepdims=keepdim)
    # return tensor_from_data(out)
    
    return tensor_from_data(
        x.numpy().mean(
            axis=axis,
            keepdims=keepdim
        )
    )

# ── Step 046  tensor_transpose ──
def tensor_transpose(x, ax1=-2, ax2=-1):
    # TODO: swap axes ax1 and ax2 of tensor x using a permutation

    candidates = ["lazydata","data","_lazydata","buffer","_data"]

    buf = None
    for name in candidates:
        if hasattr(x, name):
            buf = getattr(x, name)
            break

    if buf is None:
        arr = np.array(x)
    if hasattr(buf, "_np"):
        arr = buf._np
    else:
        arr = buf
    # Normalize the axis
    n = len(arr.shape)
    a1 = ax1 % n
    a2 = ax2 % n

    # Build permutation order
    order = list(range(n))
    order[a1], order[a2] = order[a2], order[a1]

    return x.permute(order)

    pass

# ── Step 047  tensor_matmul_2d ──
def tensor_matmul_2d(a, b):
    # TODO: Compute a 2D matrix product using reshape, expand, mul, and sum.
    # m, k = a.shape
    # _, n = b.shape

    # an = a.data._np
    # bn = b.data._np

    # a3 = an.reshape((m, k, 1))
    # b3 = bn.reshape((1, k, n))

    # prod = a3 * b3

    # result = prod.sum(axis=1)
    # return tensor_from_data(result.astype(np.float32))
    a_np = a.numpy()   # (m, k)
    b_np = b.numpy()   # (k, n)
    out = a_np @ b_np  # (m, n)

    # Wrap back into a Tensor
    return tensor_from_data(out, requires_grad=(a.requires_grad or b.requires_grad))

# ── Step 048  tensor_softmax ──
def tensor_softmax(x, axis=-1):
    # TODO: turn logits into a probability distribution along the given axis
    # arr = np.array(x)
    m = x.max(axis=axis, keepdim=True)
    e = (x - m).exp()
    den = e.sum(axis=axis, keepdim=True)
    out = e / den
    return out
    pass

# ── Step 049  tensor_log_softmax ──
# def tensor_log_softmax(x, axis=-1):
#     # TODO: compute the log of the softmax of x along axis, numerically stable
#     # m = x.max(axis=axis, keepdim=True)
#     # shifted = x - m
#     # log_sum_exp = np.log(np.exp(shifted.numpy()).sum(axis=axis, keepdims=True))
#     # lse = tensor_from_data(log_sum_exp)
#     # return shifted - lse
#     x_np = x.numpy()

#     m = np.max(
#         x_np,
#         axis=axis,
#         keepdims=True
#     )

#     shifted = x_np - m

#     lse = np.log(
#         np.exp(shifted).sum(
#             axis=axis,
#             keepdims=True
#         )
#     )

#     return tensor_from_data(
#         shifted - lse
#     )
    
def tensor_log_softmax(x, axis=-1):
    x_np = x.numpy().astype(np.float64)

    m = np.max(x_np, axis=axis, keepdims=True)
    shifted = x_np - m
    lse = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))

    out = shifted - lse
    return tensor_from_data(out)

# ── Step 050  sparse_categorical_cross_entropy ──
def sparse_categorical_cross_entropy(logits, labels):
    # TODO: mean negative log-probability of the correct class for each sample
    # need = []
    # for row in logits:
    #     for i in range(len(row)):
    #         if labels[i] == np.where(row):
    #             need.append(row)

    # log = tensor_log_softmax(need)
    # neg = -1 * log

    # sum = 0
    # for i in range(len(log)):
    #     sum+=neg[i]

    # return sum / len(log)

    # Step 1: ensure logits is a Tensor
    if isinstance(logits, Tensor):
        logits_tensor = logits
    else:
        logits_tensor = tensor_from_data(logits)

    # Step 2: compute stable log-probabilities
    log_probs = tensor_log_softmax(logits_tensor, axis=-1).numpy()

    # Step 3: flatten labels to a 1-D int array
    labels = np.asarray(labels).astype(int).reshape(-1)

    # Step 4: gather the correct class log-prob for each sample
    N = log_probs.shape[0]
    chosen = log_probs[np.arange(N), labels]   # shape (N,)

    # Step 5: negate and take mean
    loss_val = -chosen.mean()

    # Step 6: wrap back into a Tensor
    return tensor_from_data(float(loss_val))
    pass

# ── Step 051  Linear ──
class Linear:
    def __init__(self, in_features, out_features, seed=None):
        self.weight = tensor_randn(
            (in_features, out_features),
            seed=seed,
            requires_grad=True
        )

        self.bias = Tensor(
            np.zeros((out_features,), dtype=np.float32),
            requires_grad=True
        )

    def __call__(self, x):
        out = tensor_matmul_2d(x, self.weight)
        return out + self.bias

    def parameters(self):
        return [self.weight, self.bias]

# ── Step 052  MLP ──
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        # TODO: build two Linear layers (in->hidden, hidden->out)
        self.l1 = Linear(in_features, hidden,seed=seed)
        self.l2 = Linear(hidden, out_features,
        seed=None if seed is None else seed + 1)
        
        self.W1 = self.l1.weight
        self.b1 = self.l1.bias
        self.W2 = self.l2.weight
        self.b2 = self.l2.bias

    def __call__(self, x):
        # TODO: apply first layer, relu, then second layer
        # h = self.l1(x).relu()
        # out = self.l2(h)
        # return out
        # pass
        if not isinstance(x, Tensor):
            x = tensor_from_data(
                np.asarray(
                    x,
                    dtype=np.float32
                )
            )

        W1 = self.W1 if isinstance(self.W1, Tensor) else tensor_from_data(self.W1)
        b1 = self.b1 if isinstance(self.b1, Tensor) else tensor_from_data(self.b1)
        W2 = self.W2 if isinstance(self.W2, Tensor) else tensor_from_data(self.W2)
        b2 = self.b2 if isinstance(self.b2, Tensor) else tensor_from_data(self.b2)

        h = tensor_matmul_2d(x, W1)
        h = h + b1
        h = h.relu()

        out = tensor_matmul_2d(h, W2)
        out = out + b2

        return out

    def parameters(self):
        # TODO: return combined parameter list of both layers
        return (self.l1.parameters()
         + self.l2.parameters())

# ── Step 053  sgd_step ──
def sgd_step(parameters, learning_rate):
    # TODO: Update each parameter in place by subtracting lr times its gradient.
    def to_np(x):
        if isinstance(x, LazyBuffer):
            return x._np
        else:
            return np.array(x, dtype=np.float32)
    for p in parameters:
        if p.grad is None:
            continue
        data_np = to_np(p.data)
        grad_np = to_np(p.grad.data)
        updated = data_np - learning_rate*grad_np
        p.data = LazyBuffer(updated)
    return None
    pass

# ── Step 054  zero_grad ──
def zero_grad(parameters):
    # TODO: reset each parameter's .grad to None before the next backward pass
    for p in parameters:
        p.grad = None
    return None
    pass

# ── Step 055  make_toy_digit_dataset ──
def make_toy_digit_dataset(num_samples, seed=0):
    # TODO: build N noisy samples around three flattened 3x3 digit prototypes
    prototype = np.array([
        [0,1,0, 1,0,1, 0,1,0],
        [1,1,1, 0,1,0, 1,1,1],
        [1,0,1, 1,1,1, 1,0,1]
    ], dtype=np.float32)

    num_classes = prototype.shape[0]
    dim = prototype.shape[1]

    rng = np.random.RandomState(seed)

    labels = rng.randint(0, num_classes, size=num_samples).astype(np.int64)
    noise = rng.randn(num_samples, dim).astype(np.float32) * 0.1

    X = prototype[labels] + noise
    X = X.astype(np.float32)

    return X, labels
    pass

# ── Step 056  accuracy ──
def accuracy(logits, labels):
    # TODO: fraction of rows whose argmax over the class axis equals the label
    # arr = logits.data
    arr = logits.data._np if isinstance(logits, Tensor) else logits
    arr = np.asarray(arr,dtype=np.float32)
    preds = arr.argmax(axis=-1)
    return float((preds==np.asarray(labels)).mean())
    pass

# ── Step 057  train_mlp ──
# def train_mlp(X, y, epochs=50, learning_rate=0.1, hidden=16, seed=0):
    # TODO: build an MLP for X, y and run gradient descent, returning (model, loss_history)
    # X = np.asarray(X, dtype=np.float32)
    # y = np.asarray(y, dtype=np.int64).reshape(-1)

    # N,n_features = X.shape
    # n_classes = int(y.max()) + 1

    # model = MLP(n_features, hidden, n_classes, seed=seed)
    # losses = []

    # for epoch in range(epochs):
    #     # Forward pass
    #     z1 = X @ model.l1.weight.data._np + model.l1.bias.data._np
    #     h = np.maximum(z1, 0)
    #     logits = h @ model.l2.weight.data._np + model.l2.bias.data._np

    #     # Loss
    #     loss = sparse_categorical_cross_entropy(tensor_from_data(logits), y)
    #     losses.append(float(loss.numpy()))

    #     # Softmax probablities
    #     shifted = logits - logits.max(axis=1, keepdims=True)
    #     exp_scores = np.exp(shifted)
    #     prob = exp_scores / exp_scores.sum(axis=1, keepdims=True)

    #     # Gradient wrt logits
    #     dlogits = prob
    #     dlogits[np.arange(N), y] -= 1.0
    #     dlogits /= N

    #     # Backprop
    #     dW2 = h.T @ dlogits
    #     db2 = dlogits.sum(axis=0)

    #     dh = dlogits @ model.l2.weight.data._np.T
    #     dz1 = dh * (z1 > 0)

    #     dW1 = X.T @ dz1
    #     db1 = dz1.sum(axis=0)

    #     # SGD update
    #     model.l1.weight.data._np -= learning_rate * dW1.astype(np.float32)
    #     model.l1.bias.data._np   -= learning_rate * db1.astype(np.float32)

    #     model.l2.weight.data._np -= learning_rate * dW2.astype(np.float32)
    #     model.l2.bias.data._np   -= learning_rate * db2.astype(np.float32)
    
    # return model,losses
    # pass
    
def train_mlp(X, y, epochs=50, learning_rate=0.1,
              hidden=16, seed=0):

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    N, n_features = X.shape
    n_classes = int(y.max()) + 1

    model = MLP(
        n_features,
        hidden,
        n_classes,
        seed=seed
    )

    losses = []

    for _ in range(epochs):

        # Forward
        z1 = X @ model.l1.weight.data._np
        z1 = z1 + model.l1.bias.data._np

        h = np.maximum(z1, 0)

        logits = h @ model.l2.weight.data._np
        logits = logits + model.l2.bias.data._np

        # Loss
        loss = sparse_categorical_cross_entropy(
            tensor_from_data(logits),
            y
        )

        losses.append(float(loss.numpy()))

        # Softmax
        shifted = logits - logits.max(
            axis=1,
            keepdims=True
        )

        exp_scores = np.exp(shifted)

        probs = exp_scores / exp_scores.sum(
            axis=1,
            keepdims=True
        )

        # dL/dlogits
        dlogits = probs
        dlogits[np.arange(N), y] -= 1
        dlogits /= N

        # Layer 2
        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)

        # Backprop through ReLU
        dh = dlogits @ model.l2.weight.data._np.T
        dz1 = dh * (z1 > 0)

        # Layer 1
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)

        # SGD update
        model.l1.weight.data._np -= (
            learning_rate * dW1.astype(np.float32)
        )

        model.l1.bias.data._np -= (
            learning_rate * db1.astype(np.float32)
        )

        model.l2.weight.data._np -= (
            learning_rate * dW2.astype(np.float32)
        )

        model.l2.bias.data._np -= (
            learning_rate * db2.astype(np.float32)
        )

    return model, losses

# ── Step 058  evaluate_mlp ──
def evaluate_mlp(model, X_test, y_test):
    # TODO: Run the model on X_test and return its classification accuracy
    X_tensor = tensor_from_data(np.asarray(X_test))

    out = model(X_tensor)

    logits = out.numpy()

    return accuracy(logits, y_test)

# ── Scaffold (runner) ──
"""Scaffold for: Build Your Own teenygrad -- A Tiny Tensor Autograd Engine.

Runs a minimal end-to-end path: make a toy digit dataset, train a small MLP
with SGD and cross entropy, and evaluate held-out accuracy.

Every function the student implements is concatenated ABOVE this scaffold, so
they are already in this module's namespace -- call them directly (there is no
separate `solution` module to import).
"""

import numpy as np


def _logits_array(logits):
    """Best-effort unwrap of a forward output into a plain numpy array."""
    lb = getattr(logits, "lazydata", None)
    if lb is not None and hasattr(lb, "_np"):
        return np.asarray(lb._np)
    if hasattr(logits, "numpy"):
        return np.asarray(logits.numpy())
    return np.asarray(logits)


def _scalar(value):
    """Best-effort unwrap of a (possibly Tensor-wrapped) scalar into a float."""
    lb = getattr(value, "lazydata", None)
    if lb is not None and hasattr(lb, "_np"):
        return float(np.asarray(lb._np))
    if hasattr(value, "numpy"):
        return float(np.asarray(value.numpy()))
    return float(value)


def main():
    """Run the toy digit MLP training pipeline end to end."""
    np.random.seed(0)

    # --- Data ------------------------------------------------------------
    X_train, y_train = make_toy_digit_dataset(num_samples=200, seed=0)
    X_test, y_test = make_toy_digit_dataset(num_samples=60, seed=1)
    print("train features shape:", np.asarray(X_train).shape)
    print("train labels shape:  ", np.asarray(y_train).shape)
    print("first few labels:    ", np.asarray(y_train).reshape(-1)[:10])

    # --- Sanity: one forward + loss --------------------------------------
    n_features = np.asarray(X_train).shape[1]
    n_classes = int(np.asarray(y_train).max()) + 1
    probe = MLP(in_features=n_features, hidden=16, out_features=n_classes, seed=0)
    logits = probe(tensor_from_data(X_train, requires_grad=False))
    initial_loss = sparse_categorical_cross_entropy(logits, y_train)
    initial_acc = accuracy(_logits_array(logits), y_train)
    print("initial loss:    ", _scalar(initial_loss))
    print("initial accuracy:", float(initial_acc))

    # --- Training --------------------------------------------------------
    model, loss_curve = train_mlp(X_train, y_train, epochs=30, learning_rate=0.1, hidden=16, seed=0)
    curve = [float(v) for v in loss_curve]
    print("loss[0], loss[-1]:", round(curve[0], 4), round(curve[-1], 4))
    print("loss decreased:   ", curve[-1] < curve[0])

    # --- Evaluation ------------------------------------------------------
    test_acc = evaluate_mlp(model, X_test, y_test)
    print("test accuracy:   ", float(test_acc))


if __name__ == "__main__":
    main()
