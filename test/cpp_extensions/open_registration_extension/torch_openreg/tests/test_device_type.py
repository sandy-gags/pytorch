import torch
import torch_openreg
import unittest
from torch.testing._internal.common_utils import TestCase, run_tests
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    PrivateUse1TestBase,
    ops,
)
import torch.testing._internal.common_device_type as common_device_type
from torch.testing._internal.opinfo.core import DecorateInfo, OpInfo

dummy_op1 = OpInfo(
    "dummy_op1", op=lambda x: x, dtypes=common_device_type.get_all_dtypes()
)
dummy_op2 = OpInfo(
    "dummy_op2", op=lambda x: x, dtypes=common_device_type.get_all_dtypes()
)
dummy_op3 = OpInfo(
    "dummy_op3", op=lambda x: x, dtypes=common_device_type.get_all_dtypes()
)


class TestDeviceTypeOpenReg(TestCase):
    def test_normal(self, device):
        pass

    def test_to_be_skipped(self, device):
        # Should be skipped via skipped_testcases
        self.fail("test_to_be_skipped should not be run")

    @ops([dummy_op1, dummy_op2, dummy_op3])
    def test_op(self, device, dtype, op):
        if op.name == "dummy_op2":
            self.fail("dummy_op2 should be skipped via op_skips")
        if op.name == "dummy_op3":
            # This should fail, but since we decorated it with expectedFailure, the test will pass!
            self.fail("dummy_op3 fails but is decorated with expectedFailure")


class TestDeviceTypeOpenRegSkipped(TestCase):
    def test_fail(self, device):
        self.fail("TestDeviceTypeOpenRegSkipped should be skipped completely")


# Modify PrivateUse1TestBase which is automatically included for OpenReg
PrivateUse1TestBase.skipped_testcases = {
    "TestDeviceTypeOpenReg": ["test_to_be_skipped"],
    "TestDeviceTypeOpenRegSkipped": ["*"],
}
PrivateUse1TestBase.op_skips = {
    "dummy_op2": [DecorateInfo(unittest.skip("skip dummy_op2"))],
}
PrivateUse1TestBase.op_decorators = {
    "dummy_op3": [DecorateInfo(unittest.expectedFailure)],
}

instantiate_device_type_tests(TestDeviceTypeOpenReg, globals(), only_for=("openreg",))
instantiate_device_type_tests(
    TestDeviceTypeOpenRegSkipped, globals(), only_for=("openreg",)
)

if __name__ == "__main__":
    run_tests()
