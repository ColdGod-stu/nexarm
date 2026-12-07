# NexArm 视觉抓放

NexArm 单目标搜索、AprilTag 识别、视觉抓放流水线及其离线测试。

先使用 Python 3.10 或以上版本检查搜索规划，无需连接设备。

```bash
python -m mission.sector_search_fsm 1
python -m unittest discover -s tests
```

运行视觉代码需要 NumPy、OpenCV（带 aruco 模块）、PySerial、Pillow、兼容的腕部相机及舵机控制固件。使用设备前，单独完成相机内参和手眼标定并按设备安装情况核对序号与工作空间。项目历史上在 Orin 完成了一次 ID1 单瓶左后入筐实机验证，完整通过轮用时 242.1 秒。本公开候选的可重复入口是离线规划测试。

第三方依赖见 NOTICE。
