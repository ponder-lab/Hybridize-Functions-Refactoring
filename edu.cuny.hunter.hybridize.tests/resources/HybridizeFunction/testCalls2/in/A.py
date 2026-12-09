def add_one(x):
    return x + 1


def unresolved(text, flag):
    if flag:
        undefined_function()
    return [add_one][0](add_one(text.count("a")))


unresolved("a", False)
