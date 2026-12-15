import numpy as np


def store_through_element(a):
    row = a[0]
    row[1] = 0.0


def store_through_slice(a):
    rows = a[1:3]
    rows[0] = 0.0


def store_into_element_of_element(a):
    a[0][1] = 0.0


def store_into_index_array_read(a):
    rows = a[np.array([0, 1])]
    rows[0] = 0.0


def store_into_mask_read(a):
    values = a[a > 0]
    values[0] = 0.0


def store_into_sum(a):
    b = a + 1
    b[0] = 0.0


def store_into_list_index_read(a):
    rows = a[[0, 1]]
    rows[0] = 0.0


def store_into_local(a):
    b = np.zeros(3, dtype=np.float32)
    b[0] = a[0, 0]


x = np.ones((3, 3), dtype=np.float32)
store_through_element(x)
assert x[0, 1] == 0.0

x = np.ones((3, 3), dtype=np.float32)
store_through_slice(x)
assert (x[1] == 0.0).all()

x = np.ones((3, 3), dtype=np.float32)
store_into_element_of_element(x)
assert x[0, 1] == 0.0

x = np.ones((3, 3), dtype=np.float32)
store_into_index_array_read(x)
assert (x == 1.0).all()

x = np.ones((3, 3), dtype=np.float32)
store_into_mask_read(x)
assert (x == 1.0).all()

x = np.ones((3, 3), dtype=np.float32)
store_into_sum(x)
assert (x == 1.0).all()

x = np.ones((3, 3), dtype=np.float32)
store_into_list_index_read(x)
assert (x == 1.0).all()

x = np.ones((3, 3), dtype=np.float32)
store_into_local(x)
assert (x == 1.0).all()
