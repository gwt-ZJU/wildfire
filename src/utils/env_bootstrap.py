"""Windows UAM 环境自举：修复直接调用 python.exe 时 torchvision 的 _lzma DLL 缺失。
必须在任何 torchvision import 之前调用 ensure_dlls()。"""
import os


def ensure_dlls():
    dll_dir = r"D:\anaconda\Library\bin"
    if os.name == "nt" and os.path.isdir(dll_dir):
        os.add_dll_directory(dll_dir)
