import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MINIMAL_INFER = PROJECT_ROOT / "tools" / "minimal_infer.py"


def _detect_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _first_existing(*paths: Path) -> str:
    for path in paths:
        if path.exists():
            return str(path)
    return ""


class InferGui:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("RealtimeAI Inspect - Inference")
        self.root.geometry("1020x860")

        self.process = None
        self.worker = None

        self.config_var = tk.StringVar(
            value=_first_existing(
                PROJECT_ROOT / "configs" / "rtdetrv2" / "rtdetrv2_fiber.yml",
            )
        )
        self.resume_var = tk.StringVar(
            value=_first_existing(
                PROJECT_ROOT / "output" / "rtdetrv2_fiber_4" / "best.pth",
                PROJECT_ROOT / "output" / "rtdetrv2_fiber_3" / "best.pth",
                PROJECT_ROOT / "output" / "rtdetrv2_fiber" / "best.pth",
            )
        )
        self.image_dir_var = tk.StringVar(
            value=_first_existing(PROJECT_ROOT / "dataset" / "data" / "val" / "images")
        )
        self.im_file_var = tk.StringVar()
        self.save_dir_var = tk.StringVar(value=str(PROJECT_ROOT / "output" / "gui_infer_output"))
        self.device_var = tk.StringVar(value=_detect_device())
        self.score_thr_var = tk.StringVar(value="0.45")
        self.use_hq_sam_var = tk.BooleanVar(value=True)
        self.hq_sam_checkpoint_var = tk.StringVar(
            value=_first_existing(PROJECT_ROOT / "sam_hq_vit_h.pth")
        )
        self.hq_sam_model_type_var = tk.StringVar(value="vit_h")
        self.boundary_head_ckpt_var = tk.StringVar(
            value=_first_existing(PROJECT_ROOT / "output" / "boundary_head" / "boundary_head_v3_best.pth")
        )
        self.enable_refiner_var = tk.BooleanVar(value=True)
        self.refiner_ckpt_var = tk.StringVar(
            value=_first_existing(
                PROJECT_ROOT / "task_b_boundary_refinement" / "outputs" / "runs" / "refiner_v2_mid_residual" / "refiner_best.pth",
                PROJECT_ROOT / "task_b_boundary_refinement" / "outputs" / "runs" / "refiner_v3_mid_residual_attention" / "refiner_best.pth",
            )
        )
        self.refiner_input_size_var = tk.StringVar(value="160")
        self.refiner_prob_thr_var = tk.StringVar(value="0.5")
        self.refiner_abs_pad_var = tk.StringVar(value="24")
        self.refiner_pad_ratio_var = tk.StringVar(value="0.10")
        self.remove_blade_marks_var = tk.BooleanVar(value=False)
        self.skip_existing_var = tk.BooleanVar(value=True)
        self.debug_trace_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="就绪")

        self._build_ui()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill=tk.BOTH, expand=True)

        title = ttk.Label(
            main,
            text="推理界面",
            font=("Microsoft YaHei UI", 16, "bold"),
        )
        title.pack(anchor="w")

        subtitle = ttk.Label(
            main,
            text="选好模型和输入后，点击“开始推理”即可。支持单张图片和整目录推理。",
        )
        subtitle.pack(anchor="w", pady=(4, 12))

        form = ttk.Frame(main)
        form.pack(fill=tk.X)
        form.columnconfigure(1, weight=1)

        row = 0
        self._add_file_row(form, row, "Config", self.config_var, self._browse_config)
        row += 1
        self._add_file_row(form, row, "Detector 权重", self.resume_var, self._browse_resume)
        row += 1
        self._add_file_row(form, row, "图片目录", self.image_dir_var, self._browse_image_dir)
        row += 1
        self._add_file_row(form, row, "单张图片", self.im_file_var, self._browse_im_file)
        row += 1
        self._add_file_row(form, row, "输出目录", self.save_dir_var, self._browse_save_dir)
        row += 1
        self._add_text_row(form, row, "Device", self.device_var)
        row += 1
        self._add_text_row(form, row, "Score Threshold", self.score_thr_var)
        row += 1
        self._add_check_row(form, row, "启用 HQ-SAM", self.use_hq_sam_var)
        row += 1
        self._add_file_row(form, row, "HQ-SAM 权重", self.hq_sam_checkpoint_var, self._browse_hq_sam)
        row += 1
        self._add_text_row(form, row, "HQ-SAM 模型类型", self.hq_sam_model_type_var)
        row += 1
        self._add_file_row(form, row, "Boundary Head 权重", self.boundary_head_ckpt_var, self._browse_boundary_head)
        row += 1
        self._add_check_row(form, row, "启用 Task B 细化", self.enable_refiner_var)
        row += 1
        self._add_file_row(form, row, "Refiner 权重", self.refiner_ckpt_var, self._browse_refiner)
        row += 1
        self._add_text_row(form, row, "Refiner 输入尺寸", self.refiner_input_size_var)
        row += 1
        self._add_text_row(form, row, "Refiner 阈值", self.refiner_prob_thr_var)
        row += 1
        self._add_text_row(form, row, "Refiner 绝对 pad", self.refiner_abs_pad_var)
        row += 1
        self._add_text_row(form, row, "Refiner 相对 pad", self.refiner_pad_ratio_var)
        row += 1

        options = ttk.LabelFrame(main, text="附加选项", padding=10)
        options.pack(fill=tk.X, pady=(12, 12))

        ttk.Checkbutton(options, text="启用刀痕处理", variable=self.remove_blade_marks_var).pack(side=tk.LEFT, padx=(0, 16))
        ttk.Checkbutton(options, text="跳过已存在结果", variable=self.skip_existing_var).pack(side=tk.LEFT, padx=(0, 16))
        ttk.Checkbutton(options, text="输出调试日志", variable=self.debug_trace_var).pack(side=tk.LEFT)

        buttons = ttk.Frame(main)
        buttons.pack(fill=tk.X, pady=(0, 12))

        self.run_button = ttk.Button(buttons, text="开始推理", command=self.start_inference)
        self.run_button.pack(side=tk.LEFT)

        self.stop_button = ttk.Button(buttons, text="停止", command=self.stop_inference, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(8, 0))

        ttk.Button(buttons, text="打开输出目录", command=self.open_output_dir).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(buttons, text="打开汇总文件", command=self.open_summary_file).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(buttons, text="清空日志", command=self.clear_log).pack(side=tk.LEFT, padx=(8, 0))

        status = ttk.Label(main, textvariable=self.status_var)
        status.pack(anchor="w", pady=(0, 8))

        self.log_box = scrolledtext.ScrolledText(main, wrap=tk.WORD, height=24, font=("Consolas", 10))
        self.log_box.pack(fill=tk.BOTH, expand=True)

    def _add_file_row(self, parent, row, label, variable, command) -> None:
        ttk.Label(parent, text=label, width=16).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=4)
        ttk.Button(parent, text="浏览", command=command, width=10).grid(row=row, column=2, sticky="e", padx=(8, 0), pady=4)

    def _add_text_row(self, parent, row, label, variable) -> None:
        ttk.Label(parent, text=label, width=16).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=4)

    def _add_check_row(self, parent, row, label, variable) -> None:
        ttk.Label(parent, text=label, width=16).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Checkbutton(parent, variable=variable).grid(row=row, column=1, sticky="w", pady=4)

    def _browse_config(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("YAML Files", "*.yml *.yaml"), ("All Files", "*.*")])
        if path:
            self.config_var.set(path)

    def _browse_resume(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Checkpoint Files", "*.pth *.pt"), ("All Files", "*.*")])
        if path:
            self.resume_var.set(path)

    def _browse_image_dir(self) -> None:
        path = filedialog.askdirectory()
        if path:
            self.image_dir_var.set(path)
            self.im_file_var.set("")

    def _browse_im_file(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All Files", "*.*")])
        if path:
            self.im_file_var.set(path)
            self.image_dir_var.set("")

    def _browse_save_dir(self) -> None:
        path = filedialog.askdirectory()
        if path:
            self.save_dir_var.set(path)

    def _browse_hq_sam(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Checkpoint Files", "*.pth *.pt"), ("All Files", "*.*")])
        if path:
            self.hq_sam_checkpoint_var.set(path)

    def _browse_boundary_head(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Checkpoint Files", "*.pth *.pt"), ("All Files", "*.*")])
        if path:
            self.boundary_head_ckpt_var.set(path)

    def _browse_refiner(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Checkpoint Files", "*.pth *.pt"), ("All Files", "*.*")])
        if path:
            self.refiner_ckpt_var.set(path)

    def log(self, message: str) -> None:
        self.log_box.after(0, self._append_log, message)

    def _append_log(self, message: str) -> None:
        self.log_box.insert(tk.END, message.rstrip() + "\n")
        self.log_box.see(tk.END)

    def clear_log(self) -> None:
        self.log_box.delete("1.0", tk.END)

    def _build_command(self):
        config = self.config_var.get().strip()
        resume = self.resume_var.get().strip()
        image_dir = self.image_dir_var.get().strip()
        im_file = self.im_file_var.get().strip()
        save_dir = self.save_dir_var.get().strip()

        if not config or not Path(config).exists():
            raise ValueError("请先选择有效的 config 文件。")
        if not resume or not Path(resume).exists():
            raise ValueError("请先选择有效的 detector 权重。")
        if not image_dir and not im_file:
            raise ValueError("请至少选择图片目录或单张图片。")
        if image_dir and im_file:
            raise ValueError("图片目录和单张图片只能选一个。")
        if image_dir and not Path(image_dir).exists():
            raise ValueError("图片目录不存在。")
        if im_file and not Path(im_file).exists():
            raise ValueError("单张图片不存在。")
        if self.use_hq_sam_var.get():
            hq_ckpt = self.hq_sam_checkpoint_var.get().strip()
            if not hq_ckpt or not Path(hq_ckpt).exists():
                raise ValueError("启用 HQ-SAM 时，必须提供有效的 HQ-SAM 权重。")
        if self.enable_refiner_var.get():
            refiner_ckpt = self.refiner_ckpt_var.get().strip()
            if not refiner_ckpt or not Path(refiner_ckpt).exists():
                raise ValueError("启用 Task B 边界细化时，必须提供有效的 Refiner 权重。")

        command = [
            sys.executable,
            str(MINIMAL_INFER),
            "--config",
            config,
            "--resume",
            resume,
            "--save-dir",
            save_dir,
            "--device",
            self.device_var.get().strip() or "cpu",
            "--score-thr",
            self.score_thr_var.get().strip() or "0.45",
        ]

        if image_dir:
            command.extend(["--image-dir", image_dir])
        if im_file:
            command.extend(["--im-file", im_file])

        if self.use_hq_sam_var.get():
            command.extend(
                [
                    "--use-hq-sam",
                    "--hq-sam-checkpoint",
                    self.hq_sam_checkpoint_var.get().strip(),
                    "--hq-sam-model-type",
                    self.hq_sam_model_type_var.get().strip() or "vit_h",
                ]
            )

        boundary_head = self.boundary_head_ckpt_var.get().strip()
        if boundary_head:
            command.extend(["--boundary-head-ckpt", boundary_head])

        if self.enable_refiner_var.get():
            command.extend(
                [
                    "--refiner-ckpt",
                    self.refiner_ckpt_var.get().strip(),
                    "--refiner-input-size",
                    self.refiner_input_size_var.get().strip() or "160",
                    "--refiner-prob-thr",
                    self.refiner_prob_thr_var.get().strip() or "0.5",
                    "--refiner-abs-pad",
                    self.refiner_abs_pad_var.get().strip() or "24",
                    "--refiner-pad-ratio",
                    self.refiner_pad_ratio_var.get().strip() or "0.10",
                ]
            )

        if self.remove_blade_marks_var.get():
            command.append("--remove-blade-marks")
        if self.skip_existing_var.get():
            command.append("--skip-existing")
        if self.debug_trace_var.get():
            command.append("--debug-trace")

        return command, save_dir

    def start_inference(self) -> None:
        if self.process is not None:
            messagebox.showinfo("提示", "当前已有任务在运行。")
            return

        try:
            command, save_dir = self._build_command()
        except Exception as exc:
            messagebox.showerror("参数错误", str(exc))
            return

        Path(save_dir).mkdir(parents=True, exist_ok=True)
        self.clear_log()
        self.log("开始推理...")
        self.log(" ".join(command))
        self.status_var.set("推理中")
        self.run_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)

        self.worker = threading.Thread(target=self._run_process, args=(command,), daemon=True)
        self.worker.start()

    def _run_process(self, command) -> None:
        try:
            self.process = subprocess.Popen(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert self.process.stdout is not None
            for line in self.process.stdout:
                self.log(line)
            return_code = self.process.wait()
            if return_code == 0:
                self.status_var.set("推理完成")
                self.log("推理完成。")
                self._log_summary_outputs()
            else:
                self.status_var.set("推理失败")
                self.log(f"推理失败，退出码: {return_code}")
        except Exception as exc:
            self.status_var.set("推理失败")
            self.log(f"推理启动失败: {exc}")
        finally:
            self.process = None
            self.root.after(0, self._reset_buttons)

    def _reset_buttons(self) -> None:
        self.run_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)

    def stop_inference(self) -> None:
        if self.process is None:
            return
        try:
            self.process.terminate()
            self.log("已请求停止当前推理任务。")
            self.status_var.set("已停止")
        except Exception as exc:
            self.log(f"停止失败: {exc}")

    def open_output_dir(self) -> None:
        save_dir = self.save_dir_var.get().strip()
        if not save_dir:
            messagebox.showinfo("提示", "请先设置输出目录。")
            return
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(path))

    def _log_summary_outputs(self) -> None:
        save_dir = Path(self.save_dir_var.get().strip())
        summary_json = save_dir / "inference_summary.json"
        manifest_csv = save_dir / "inference_manifest.csv"
        if summary_json.exists():
            self.log(f"批量汇总: {summary_json}")
        if manifest_csv.exists():
            self.log(f"结果清单: {manifest_csv}")

    def open_summary_file(self) -> None:
        save_dir = self.save_dir_var.get().strip()
        if not save_dir:
            messagebox.showinfo("提示", "请先设置输出目录。")
            return

        base = Path(save_dir)
        for candidate in (base / "inference_manifest.csv", base / "inference_summary.json"):
            if candidate.exists():
                os.startfile(str(candidate))
                return

        messagebox.showinfo("提示", "当前输出目录下还没有汇总文件，请先完成一次推理。")


def main() -> None:
    root = tk.Tk()
    style = ttk.Style()
    if "vista" in style.theme_names():
        style.theme_use("vista")
    app = InferGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
