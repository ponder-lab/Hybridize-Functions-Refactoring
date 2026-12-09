def add_one(x):
    return x + 1


def add_two(x):
    return x + 2


def add_three(x):
    return x + 3


def add_four(x):
    return x + 4


def add_five(x):
    return x + 5


add_one(1)
add_two(add_three(2))
add_four(3)
add_five(add_five(4))
