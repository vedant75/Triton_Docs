import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr
):
    # Identify the program to execute
    PID = tl.program_id(axis=0)
    # Starting index of the Blocks
    start = PID * BLOCK_SIZE
    # Identify where this  thread block will operate
    offset = start + tl.arange(0, BLOCK_SIZE)
    # Don't read/write past the end of tensors
    mask = offset < n_elements

    # load the program
    x = tl.load(x_ptr + offset, mask=mask, other=0.0)
    y = tl.load(y_ptr + offset, mask=mask, other=0.0)

    # compute
    output = x + y

    # store the values
    tl.store(output_ptr + offset, output, mask=mask)

def add(x, y):
    # Check input
    assert x.is_cuda and y.is_cuda # x, y should be on the GPU
    assert x.dtype == y.dtype # dtypes must be same
    assert x.shape == y.shape # shapes should be same
    assert x.device == y.device # both should be on same device
    assert x.is_contiguous() and y.is_contiguous(), (
        'This simple kernel expects contiguous tensors'
    )

    # first create a output where we have to store the addition
    # with same shape, and dtype of x
    output = torch.empty_like(x)

    # number of elements in x:
    n_elements = x.numel()

    # Create a grid
    # grid should be an for how many Triton program instances are needed.
    # triton.cdiv will perform: (n_elements + (BLOCK_SIZE - 1)) // BLOCK_SIZE
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )

    # call kernel
    add_kernel[grid](
        x,
        y,
        output,
        n_elements,
        BLOCK_SIZE=256,
    )

    return output

# Testing the function

def test_add(
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    """Test one shape and dtype combination."""

    x = torch.randn(
        shape,
        device="cuda",
        dtype=dtype,
    )

    y = torch.randn(
        shape,
        device="cuda",
        dtype=dtype,
    )

    triton_output = add(x, y)
    torch_output = x + y

    # Force the GPU to finish so asynchronous errors appear here.
    torch.cuda.synchronize()

    # PyTorch selects appropriate default tolerances based on dtype.
    torch.testing.assert_close(
        triton_output,
        torch_output,
    )

    # Verify output metadata too.
    assert triton_output.shape == x.shape
    assert triton_output.dtype == x.dtype
    assert triton_output.device == x.device
    assert triton_output.is_contiguous()

    print(
        f"PASSED | shape={str(shape):>12} "
        f"| dtype={str(dtype):>13} "
        f"| elements={x.numel():>6}"
    )


def run_correctness_tests() -> None:
    """Run tests that exercise different grid and masking cases."""

    test_shapes = [
        (0,),        # Empty tensor
        (1,),        # One element
        (100,),      # Smaller than BLOCK_SIZE
        (255,),      # One below BLOCK_SIZE
        (256,),      # Exactly one full program
        (257,),      # One full program plus one masked element
        (511,),      # Two programs, partial final program
        (512,),      # Exactly two full programs
        (1000,),     # Four programs, partial final program
        (4096,),     # Multiple complete programs
        (4097,),     # Multiple programs plus one extra element
        (31, 17),    # Multidimensional contiguous tensor
    ]

    test_dtypes = [
        torch.float32,
        torch.float16,
    ]

    print("GPU:", torch.cuda.get_device_name(0))
    print("Running Triton vector-addition tests...\n")

    for dtype in test_dtypes:
        for shape in test_shapes:
            test_add(shape, dtype)

    print("\nAll correctness tests passed.")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-capable GPU is required to run this Triton kernel."
        )

    torch.manual_seed(0)
    run_correctness_tests()