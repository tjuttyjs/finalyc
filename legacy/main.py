# main.py
import warnings
import multiprocessing
import time
import sys
import threading
import queue  # 导入 queue 模块用于处理 Empty 异常
from typing import Optional

# 忽略 jieba 的 pkg_resources 弃用警告
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

from config import SystemState
from tts import TTSEngine

# 导入功能模块 (Emotion 模块改为在类中懒加载)
from hardware import LEDController, AudioDevice
from asr import ASREngine
from llm import LLMEngine
from features import ScheduleCommandHandler, NewsCommandHandler, FestivalCommandHandler, MessageBoardCommandHandler, WeatherCommandHandler, ScheduleCategory

class VoiceAssistant:
    def __init__(self, mock_mode: bool = False):
        self.mock_mode = mock_mode
        self.state = SystemState.INITIALIZING

        # 硬件反馈
        self.led = LEDController(mock=mock_mode)
        # 日程管理（本地）
        self.schedule_handler = ScheduleCommandHandler()
        # 新闻查询
        self.news_handler = NewsCommandHandler()
        # 天气查询
        self.weather_handler = WeatherCommandHandler()
        # 节日提醒
        self.festival_handler = FestivalCommandHandler()
        # 留言板（稍后初始化，需要speaker_recognizer）
        self.message_board_handler = None
        self.reminder_thread = threading.Thread(target=self.reminder_loop, daemon=True)

        # 多轮对话状态管理
        self.dialog_state = None  # None 或 "waiting_schedule_continue"
        self.pending_schedule_data = {}  # 存放等待用户确认的数据

        # -----------------------------------------------------------
        # 1. 初始化情感识别引擎
        #    (改为在方法内部导入，防止子进程启动时重复加载导致崩溃)
        # -----------------------------------------------------------
        print("[System] 正在加载情感识别模块...")
        try:
            from emotion import EmotionRecognizer  # <--- 关键修改：懒加载
            self.emotion_engine = EmotionRecognizer()
            self.current_emotion = "neutral"  # 默认情感
        except Exception as e:
            print(f"[Error] 情感模块加载失败: {e}")
            self.emotion_engine = None
            self.current_emotion = "neutral"

        # -----------------------------------------------------------
        # 2. 初始化语音增强器
        # -----------------------------------------------------------
        print("[System] 正在加载语音增强模块...")
        try:
            from enhancement import AudioEnhancer
            self.audio_enhancer = AudioEnhancer()
        except Exception as e:
            print(f"[Error] 语音增强模块加载失败: {e}")
            self.audio_enhancer = None

        # -----------------------------------------------------------
        # 3. 初始化声纹识别器
        # -----------------------------------------------------------
        print("[System] 正在加载声纹识别模块...")
        try:
            from speaker import ECAPATDNNRecognizer
            self.speaker_recognizer = ECAPATDNNRecognizer()
            self.current_speaker = "unknown"
            # 初始化留言板处理器（需要speaker_recognizer）
            self.message_board_handler = MessageBoardCommandHandler(self.speaker_recognizer)
        except Exception as e:
            print(f"[Error] 声纹识别模块加载失败: {e}")
            self.speaker_recognizer = None
            self.current_speaker = "unknown"
            self.message_board_handler = None

        # -----------------------------------------------------------
        # 2. 定义队列
        # -----------------------------------------------------------
        self.q_audio = multiprocessing.Queue(maxsize=2000)      # Mic -> ASR (原始PCM)
        
        # 将 ASR 和 LLM 的连接断开，中间由主线程中转
        self.q_asr_output = multiprocessing.Queue()             # ASR -> Main (识别结果)
        self.q_llm_input = multiprocessing.Queue()              # Main -> LLM (文本+情感)
        
        self.q_asr_cmd = multiprocessing.Queue()                # Main -> ASR (控制指令)
        self.q_tts_text = multiprocessing.Queue()               # LLM -> TTS (流式文本)
        self.q_event = multiprocessing.Queue()                  # TTS -> Main (播放结束事件)
        self.q_cmd_input = multiprocessing.Queue()              # Keyboard -> Main

        # -----------------------------------------------------------
        # 4. 启动子进程
        # -----------------------------------------------------------
        # ASR 进程：输出到 q_asr_output，传入语音增强器和声纹识别器
        self.p_asr = ASREngine(self.q_audio, self.q_asr_output, self.q_asr_cmd, mock=mock_mode, enhancer=self.audio_enhancer, speaker_recognizer=self.speaker_recognizer)
        
        # LLM 进程：输入改为 q_llm_input
        self.p_llm = LLMEngine(self.q_llm_input, self.q_tts_text, mock=mock_mode)
        
        self.p_tts = TTSEngine(self.q_tts_text, self.q_event, audio_device_mock=mock_mode)

        self.is_recording = False
        
        # 音频缓冲区 (用于情感分析)
        self.audio_buffer = bytearray()
        
        # 队列溢出计数器（避免日志刷屏）
        self._queue_overflow_count = 0

    def start(self):
        print("=" * 50)
        print("  语音交互系统 (含情感识别+声纹识别) 启动")
        print("  [回车键]    切换 录音 / 停止并发送")
        print("  [register]  启动声纹注册工具")
        print("  [users]     查看已注册用户")
        print("  [setroot]   设置root用户 (格式: setroot 用户名)")
        print("  [q] + 回车  退出程序")
        print("=" * 50)

        self.p_asr.start()
        self.p_llm.start()
        self.p_tts.start()

        self.input_thread = threading.Thread(target=self.console_listener, daemon=True)
        self.input_thread.start()

        # 启动日程定时提醒线程
        self.reminder_thread.start()

        self.switch_state(SystemState.IDLE)
        self.run_loop()

    def console_listener(self):
        """后台线程监听键盘输入"""
        while True:
            try:
                cmd = input()
                self.q_cmd_input.put(cmd.strip().lower())
            except EOFError:
                break

    def run_loop(self):
        audio_dev = AudioDevice(mock=self.mock_mode)
        audio_dev.start_stream()

        # 首次启动时检查节日提醒
        self._check_festival_reminders()

        print("\n[System] 就绪。按回车开始对话...")

        try:
            while True:
                # ==========================
                # 1. 处理键盘交互
                # ==========================
                if not self.q_cmd_input.empty():
                    cmd = self.q_cmd_input.get()

                    if cmd == "q":
                        self.shutdown()
                    elif cmd == "register":
                        self.start_speaker_registration()
                    elif cmd == "users":
                        self.show_registered_users()
                    elif cmd.startswith("setroot"):
                        self.handle_setroot_command(cmd)
                    else:
                        if self.is_recording:
                            # -------- 停止录音 --------
                            print("\n✅ 录音结束，正在分析...", end="")
                            self.is_recording = False
                            self.switch_state(SystemState.THINKING)
                            
                            # A. 执行情感分析 (使用 buffer 中的数据)
                            if self.emotion_engine and len(self.audio_buffer) > 0:
                                try:
                                    # 注意：emotion_engine.analyze 需要 bytes 类型
                                    emo_label = self.emotion_engine.analyze(bytes(self.audio_buffer))
                                    self.current_emotion = emo_label
                                    print(f" [检测情感: {emo_label}]")
                                except Exception as e:
                                    print(f" [情感分析出错: {e}]")
                                    self.current_emotion = "neutral"
                            else:
                                self.current_emotion = "neutral"
                            
                            # 清空音频缓冲，准备下一次
                            self.audio_buffer.clear()

                            # B. 通知 ASR 提交识别
                            self.q_asr_cmd.put("COMMIT")

                        else:
                            # -------- 开始录音 --------
                            print("\n🔴 正在录音... (说完按回车)", end="", flush=True)
                            self.is_recording = True
                            self.switch_state(SystemState.LISTENING)
                            self.audio_buffer.clear() # 确保缓冲干净
                            self.q_asr_cmd.put("RESET")

                # ==========================
                # 2. 读取音频硬件流
                # ==========================
                pcm = audio_dev.read_chunk()

                if self.is_recording:
                    # 分发音频数据
                    # 1. 给 ASR (用于转文字)
                    if not self.q_audio.full():
                        self.q_audio.put(pcm)
                        self._queue_overflow_count = 0  # 重置计数器
                    else:
                        self._queue_overflow_count += 1
                        # 每100次溢出只提示一次，避免刷屏
                        if self._queue_overflow_count % 100 == 1:
                            print(f"[Warning] 音频队列已满，丢弃数据 ({self._queue_overflow_count}帧)")
                    
                    # 2. 给 Emotion (存入缓冲)
                    self.audio_buffer.extend(pcm)

                # ==========================
                # 3. 处理 ASR 识别结果并转发给 LLM
                # ==========================
                try:
                    # 检查是否有 ASR 结果输出
                    while not self.q_asr_output.empty():
                        asr_data = self.q_asr_output.get_nowait()
                        
                        # 兼容处理：asr_data 可能是纯文本字符串，也可能是字典
                        text = ""
                        emotion = "neutral"
                        speaker = "unknown"

                        if isinstance(asr_data, dict):
                            text = asr_data.get("text", "")
                            emotion = asr_data.get("emotion", "neutral")
                            speaker = asr_data.get("speaker", "unknown")
                        elif isinstance(asr_data, str):
                            text = asr_data

                        if text:
                            print(f"[Main] 识别文本: {text}")
                            if speaker != "unknown":
                                print(f"[Main] 说话人: {speaker}")
                                # 识别到用户时，自动检查并告知留言
                                if self.message_board_handler:
                                    auto_notify = self.message_board_handler.notify_user_messages(speaker)
                                    if auto_notify:
                                        print(f"[Main] 自动告知留言: {auto_notify}")
                                        self.q_tts_text.put(
                                            {"text_chunk": auto_notify, "end": True}
                                        )
                                        # 更新当前状态
                                        self.current_emotion = "neutral"
                                        self.current_speaker = "unknown"
                                        continue  # 跳过后续处理，直接播放留言

                            # 先尝试作为"留言板"命令处理
                            message_board_reply = None
                            if self.message_board_handler:
                                message_board_reply = self.message_board_handler.handle(text, speaker)
                            
                            if message_board_reply:
                                print(f"[Main] 留言板回复: {message_board_reply}")
                                self.q_tts_text.put(
                                    {"text_chunk": message_board_reply, "end": True}
                                )
                            # 再尝试作为"日程管理"命令处理
                            elif schedule_reply := self.schedule_handler.handle(text):
                                # 检查是否是部分查询结果（需要多轮对话）
                                if schedule_reply.startswith("PARTIAL_QUERY:"):
                                    # 格式: PARTIAL_QUERY:语音文本:总数:已显示数
                                    parts = schedule_reply.split(":", 3)
                                    if len(parts) >= 4:
                                        _, voice_text, total_str, displayed_str = parts
                                        try:
                                            total_count = int(total_str)
                                            displayed_count = int(displayed_str)

                                            # 保存剩余数据到对话状态
                                            self.dialog_state = "waiting_schedule_continue"
                                            self.pending_schedule_data = {
                                                "total_count": total_count,
                                                "displayed_count": displayed_count,
                                                "voice_text": voice_text
                                            }

                                            print(f"[Main] 部分日程查询回复: {voice_text}")
                                            self.q_tts_text.put(
                                                {"text_chunk": voice_text, "end": True}
                                            )
                                        except ValueError:
                                            # 解析失败，当作普通回复
                                            print(f"[Main] 日程管理回复: {schedule_reply}")
                                            self.q_tts_text.put(
                                                {"text_chunk": schedule_reply, "end": True}
                                            )
                                    else:
                                        # 格式错误，当作普通回复
                                        print(f"[Main] 日程管理回复: {schedule_reply}")
                                        self.q_tts_text.put(
                                            {"text_chunk": schedule_reply, "end": True}
                                        )
                                else:
                                    # 普通日程回复
                                    print(f"[Main] 日程管理回复: {schedule_reply}")
                                    self.q_tts_text.put(
                                        {"text_chunk": schedule_reply, "end": True}
                                    )
                            # 再尝试作为"天气查询"命令处理
                            elif weather_reply := self.weather_handler.handle(text):
                                print(f"[Main] 天气查询回复: {weather_reply}")
                                self.q_tts_text.put(
                                    {"text_chunk": weather_reply, "end": True}
                                )
                            # 再尝试作为"新闻查询"命令处理
                            elif news_reply := self.news_handler.handle(text):
                                # 直接把结果发给 TTS，不再调用 LLM
                                print(f"[Main] 新闻查询回复: {news_reply}")
                                self.q_tts_text.put(
                                    {"text_chunk": news_reply, "end": True}
                                )
                            # 再尝试作为"节日提醒"命令处理
                            elif festival_reply := self.festival_handler.handle(text):
                                # 直接把结果发给 TTS，不再调用 LLM
                                print(f"[Main] 节日提醒回复: {festival_reply}")
                                self.q_tts_text.put(
                                    {"text_chunk": festival_reply, "end": True}
                                )
                            else:
                                # 检查多轮对话状态
                                if self.dialog_state == "waiting_schedule_continue":
                                    # 用户可能在回应"是否继续念剩下的日程"
                                    continue_reply = self._handle_schedule_continue(text)
                                    if continue_reply:
                                        print(f"[Main] 日程继续回复: {continue_reply}")
                                        self.q_tts_text.put(
                                            {"text_chunk": continue_reply, "end": True}
                                        )
                                        # 完成后清除对话状态
                                        self.dialog_state = None
                                        self.pending_schedule_data = {}
                                    else:
                                        # 不是继续指令，当作普通对话
                                        # --- 默认：打包 文本 + 情感 + 声纹 发给 LLM ---
                                        packet = {
                                            "text": text,
                                            "emotion": emotion,
                                            "speaker": speaker
                                        }
                                        self.q_llm_input.put(packet)
                                else:
                                    # --- 默认：打包 文本 + 情感 + 声纹 发给 LLM ---
                                    packet = {
                                        "text": text,
                                        "emotion": emotion,
                                        "speaker": speaker
                                    }
                                    self.q_llm_input.put(packet)

                            # 更新当前状态
                            self.current_emotion = "neutral"
                            self.current_speaker = "unknown"

                except queue.Empty:
                    pass

                # ==========================
                # 4. 状态流转 (THINKING -> SPEAKING)
                # ==========================
                if not self.q_tts_text.empty() and self.state == SystemState.THINKING:
                    self.switch_state(SystemState.SPEAKING)

                # ==========================
                # 5. 监听 TTS 播放结束
                # ==========================
                while not self.q_event.empty():
                    evt = self.q_event.get()
                    if evt == "TTS_FINISHED" and not self.is_recording:
                        self.switch_state(SystemState.IDLE)
                        print("\n[System] 回复完毕。按回车继续...")

                time.sleep(0.002)

        except KeyboardInterrupt:
            self.shutdown()

    def switch_state(self, s: SystemState):
        self.state = s
        self.led.set_state(s)

    def _build_reminder_text(self, item):
        """生成提醒话术：优先使用为该日程预先生成的 LLM 文本。"""
        # 若日程本身带有 LLM 生成的提醒语句，优先使用
        reminder_text = getattr(item, "reminder_text", None)
        if reminder_text:
            return reminder_text

        # 否则退回到本地模板
        title = item.title or "该做的事情"

        # 是否有明确时间（用于稍微丰富一点语气）
        has_time = bool(item.time)

        if item.category == ScheduleCategory.MEDICATION:
            if has_time:
                return f"现在到吃药时间啦，记得{title}。"
            return f"别忘了吃药哦，记得{title}。"

        if item.category == ScheduleCategory.ROUTINE:
            if has_time:
                return f"现在到时间啦，按计划该{title}了。"
            return f"提醒你按作息安排，记得{title}。"

        if item.category == ScheduleCategory.TODO:
            if has_time:
                return f"现在差不多该处理一下待办啦，记得{title}。"
            return f"提醒你有个事情别忘了，记得{title}。"

        # 兜底
        if has_time:
            return f"现在到你设定的时间啦，记得{title}。"
        return f"提醒你一下，记得{title}。"

    def reminder_loop(self):
        """后台轮询日程，按时间主动提醒。"""
        from datetime import datetime

        while True:
            try:
                now = datetime.now()
                manager = self.schedule_handler.manager
                due_items = manager.get_due_items(now)
                for it in due_items:
                    msg = self._build_reminder_text(it)
                    print(f"[Reminder] {msg}")
                    # 直接推给 TTS 播放
                    self.q_tts_text.put({"text_chunk": msg, "end": True})

                    # 一次性提醒（完整日期时间）在触发后自动删除
                    if it.time and len(it.time) == 16 and " " in it.time:
                        try:
                            manager.delete_item(it.id)
                            print(f"[Reminder] 已自动删除一次性日程（编号 {it.id}）")
                        except Exception as e:
                            print(f"[Reminder] 自动删除日程失败: {e}")
            except Exception as e:
                print(f"[Reminder] 定时提醒出错: {e}")

            # 每 30 秒检查一次
            time.sleep(30)

    def start_speaker_registration(self):
        """启动声纹注册流程"""
        print("\n🎤 启动声纹注册工具...")
        try:
            # 导入注册工具
            from register_speaker import SpeakerRegistrationTool

            # 创建注册工具实例
            tool = SpeakerRegistrationTool()

            # 运行注册工具
            tool.run()

            print("\n✅ 返回语音助手主界面")
            print("按回车键继续对话...")

        except Exception as e:
            print(f"❌ 启动注册工具失败: {e}")
            print("请手动运行: python register_speaker.py")

    def show_registered_users(self):
        """显示已注册用户"""
        try:
            users = self.speaker_recognizer.get_user_list()
            if users:
                root_user = self.speaker_recognizer.get_root_user()
                print(f"\n👥 已注册用户 ({len(users)} 个):")
                for user in users:
                    count = self.speaker_recognizer.get_user_count(user)
                    is_root = "👑" if user == root_user else ""
                    status = "✅" if count >= 3 else "⚠️ "
                    print(f"  {status} {is_root} {user}: {count} 个样本")
                if root_user:
                    print(f"\n👑 Root用户: {root_user}")
            else:
                print("\n📭 暂无注册用户")
                print("输入 'register' 开始注册声纹")
        except Exception as e:
            print(f"❌ 获取用户列表失败: {e}")

    def handle_setroot_command(self, cmd: str):
        """处理设置root用户命令"""
        try:
            parts = cmd.split()
            if len(parts) < 2:
                print("\n❌ 用法: setroot 用户名")
                print("例如: setroot user001")
                return

            user_id = parts[1]
            if self.speaker_recognizer:
                success = self.speaker_recognizer.set_root_user(user_id)
                if success:
                    print(f"\n✅ 已设置 {user_id} 为root用户")
                else:
                    print(f"\n❌ 设置失败：用户 {user_id} 未注册")
            else:
                print("\n❌ 声纹识别器未初始化")
        except Exception as e:
            print(f"\n❌ 设置root用户失败: {e}")

    def _handle_schedule_continue(self, text: str) -> Optional[str]:
        """处理多轮对话：用户确认是否继续念剩下的日程"""
        text = text.lower().strip()

        # 检查是否是肯定的回应
        affirmative_keywords = [
            "继续", "念完", "全部说完", "剩下的", "对", "是的", "好", "嗯",
            "yes", "yep", "go ahead", "tell me", "继续念"
        ]

        is_affirmative = any(keyword in text for keyword in affirmative_keywords)

        if not is_affirmative:
            # 检查是否是否定的回应
            negative_keywords = [
                "不用", "不念了", "算了", "no", "nope", "stop", "够了"
            ]
            is_negative = any(keyword in text for keyword in negative_keywords)
            if is_negative:
                return "好的，不继续念了。"

        # 用户同意继续，生成剩余日程的语音文本
        if not self.pending_schedule_data:
            return "抱歉，我记不清刚才的内容了。"

        total_count = self.pending_schedule_data.get("total_count", 0)
        displayed_count = self.pending_schedule_data.get("displayed_count", 0)

        # 获取剩余的日程
        remaining_items = self.schedule_handler.manager.list_items()
        remaining_items = remaining_items[displayed_count:]  # 跳过已显示的

        if not remaining_items:
            return "没有更多日程了。"

        # 生成剩余部分的语音文本
        lines = []
        for i, it in enumerate(remaining_items, displayed_count + 1):
            time_part = f"{it.time}，" if it.time else ""
            lines.append(f"第{i}条，{time_part}{it.title}，编号是{it.id}")

        return "继续念剩下的：" + " ".join(lines) + "。"

    def _check_festival_reminders(self):
        """检查并播放节日提醒（在程序启动时调用）"""
        try:
            festival_reminder = self.festival_handler.check_and_remind_festivals()
            if festival_reminder:
                print(f"[Festival] 节日提醒: {festival_reminder}")
                self.q_tts_text.put({"text_chunk": festival_reminder, "end": True})
                # 等待提醒播放完成
                import time
                time.sleep(2)  # 简单等待，实际应该等待TTS播放完成
        except Exception as e:
            print(f"[Festival] 检查节日提醒失败: {e}")

    def shutdown(self):
        print("\n正在退出...")
        self.p_asr.terminate()
        self.p_llm.terminate()
        self.p_tts.terminate()
        sys.exit(0)


if __name__ == "__main__":
    # Windows下多进程必须放在 if __name__ == "__main__": 之下
    app = VoiceAssistant(mock_mode=False) 
    app.start()