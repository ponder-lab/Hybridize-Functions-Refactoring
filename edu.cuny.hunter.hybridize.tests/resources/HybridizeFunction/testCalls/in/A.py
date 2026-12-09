def add_one(x):
    return x + 1


class Model:
    def inference(self, y):
        return add_one(y)

    def __call__(self, z):
        return self.inference(z)


def main():
    model = Model()
    return model.inference(1)


if __name__ == "__main__":
    main()
