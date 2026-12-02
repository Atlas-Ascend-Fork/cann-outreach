import te.lang.cce
from te import tvm
from topi import generic

def add_customer_compute(x1, x2, out):
    res = te.lang.cce.vadd(x1, x2)
    return res

def add_customer_schedule(sch, res):
    generic.auto_schedule(sch)