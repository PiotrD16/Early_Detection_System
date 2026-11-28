#include <torch/torch.h>

#include <iostream>

int main()
{
    std::cout << "LibTorch: " << torch::torch_version() << '\n';

    torch::Tensor tensor = torch::rand({2, 3});
    std::cout << tensor << '\n';

    return 0;
}

