# 回档与数据恢复

七个发布标签是阶段回档点。开发分支按顺序保留提交，最终清单记录每个标签的完整 SHA、模型及配置摘要和数据库版本。[版本清单](VERSION_MANIFEST.json)

| 标签 | SQLite user_version | 该版本可读取的新增结构 |
|---|---:|---|
| v0.1.0 | 0 | checkpoint |
| v0.2.0 | 1 | preferences |
| v0.3.0 | 2 | model_checkpoint |
| v0.4.0 | 3 | memory |
| v0.5.0 | 4 | usage |
| v0.6.0 | 5 | replay、model_versions、active_model |
| v0.6.1 | 5 | 认知设置与限流复用 preferences |

1. 在已安装的 V0.6.1 工程双击 **rollback.bat**，选择 1–7。需要 Git for Windows；使用 ZIP 下载的工程还需要从 GitHub 取得历史提交。也可在终端运行 `rollback.bat --version v0.4.0`。
2. 脚本在工程旁建立全新目录，`backup/` 保存当前数据目录副本，其中活动数据库使用 SQLite 在线备份。DPAPI 密钥文件留在原配置目录，使用隔离安装时可在设置中重新输入。若指定了自定义数据路径，传入 `--state-dir "D:\PetData"`。为包含最后一次尚未保存的神经状态，可先正常退出桌宠。
3. `source/` 是对应标签的独立 detached checkout，脚本对照发布清单核验 SHA。`data/` 是隔离的数据副本。回退时只在此副本中投影该版本认识的表，并尽可能选回匹配权重的神经快照。旧版无法读取的记忆、回放和权重仍保存在完整备份和原数据目录。
4. 在新目录的**顶层**双击 install.bat，然后双击 run.bat。顶层启动器明确传入隔离的 data 路径。原工程、原工作树和原用户数据均保留。也可通过 `--output` 指定尚不存在的新目录。
5. **update.bat** 使用相同流程建立本交付最新发布版 v0.6.1 的独立安装。后续在隔离安装上操作时，将对应 data 路径传给回档脚本。

应用每次升级已有数据库前，另存一份 `backups/schema-<版本>-<随机标识>.sqlite3`。回档目录中的备份可能包含用户自行保存的记忆。若回档工具中途失败，报错目录可用于检查已生成的备份；重新运行时选择新目录。
