"""The dispatch workspace hosted by the Visual Analysis desktop window."""

from argparse import ArgumentParser
from copy import deepcopy
from ctypes import WinDLL, byref, c_ssize_t, wintypes
from datetime import date, timedelta
from pathlib import Path
from queue import Empty, Queue
from shutil import copyfile
from tempfile import NamedTemporaryFile
from threading import Thread
import os
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from incident_reports import (DETAIL_FIELDS, LEDGER_FIELDS, PERIOD_LABELS, export_dashboard, export_incidents,
                              export_statistics, stat_key, stat_values)
from incident_rules import CATEGORIES, OTHER
from incident_service import (Ledger, STAT_FIELDS, category_counts, classify_records, local_home,
                              period_stats, read_jurisdiction, save_default_rules)
from workbook_io import ALIASES, worksheets


PALETTE = {
    "canvas": "#eff2f6", "surface": "#ffffff", "blue": "#1848a4", "selected": "#10357f",
    "accent": "#1f59bf", "ink": "#253140", "muted": "#4c5c71", "border": "#c9d3df",
    "heading": "#e8eff8", "stripe": "#f5f8fc", "warning": "#a55a14",
}
FONT = "Microsoft YaHei UI"
FILE_TYPES = [("Excel 工作簿", "*.xlsx *.xls")]
EXPORT_TYPES = [("Excel 工作簿", "*.xlsx")]


def attach(root, host):
    user = WinDLL("user32", use_last_error=True)
    hwnd = wintypes.HWND
    user.GetParent.argtypes, user.GetParent.restype = [hwnd], hwnd
    user.SetParent.argtypes, user.SetParent.restype = [hwnd, hwnd], hwnd
    user.GetWindowLongPtrW.argtypes, user.GetWindowLongPtrW.restype = [hwnd, wintypes.INT], c_ssize_t
    user.SetWindowLongPtrW.argtypes = [hwnd, wintypes.INT, c_ssize_t]
    user.SetWindowLongPtrW.restype = c_ssize_t
    user.GetClientRect.argtypes = [hwnd, wintypes.LPRECT]
    user.IsWindow.argtypes = [hwnd]
    user.IsWindowVisible.argtypes = [hwnd]
    user.SetWindowPos.argtypes = [hwnd, hwnd, wintypes.INT, wintypes.INT, wintypes.INT, wintypes.INT, wintypes.UINT]
    root.overrideredirect(True)
    root.deiconify()
    root.update_idletasks()
    wrapper = user.GetParent(root.winfo_id())
    if not wrapper or not user.IsWindow(host):
        raise RuntimeError("找不到警情分析宿主窗口。")
    style = user.GetWindowLongPtrW(wrapper, -16)
    user.SetWindowLongPtrW(wrapper, -16, (style & ~0x80000000) | 0x40000000)
    user.SetParent(wrapper, host)
    if user.GetParent(wrapper) != host:
        raise RuntimeError("无法将警情分析嵌入主窗口。")
    last = None

    def sync():
        nonlocal last
        if not user.IsWindow(host):
            root.destroy()
            return
        rect = wintypes.RECT()
        if user.GetClientRect(host, byref(rect)):
            size = rect.right - rect.left, rect.bottom - rect.top
            if size != last and min(size) > 0:
                root.geometry(f"{size[0]}x{size[1]}+0+0")
                user.SetWindowPos(wrapper, 0, 0, 0, *size, 0x0010 | 0x0020 | 0x0040)
                last = size
            if user.IsWindowVisible(host) and not user.IsWindowVisible(wrapper):
                user.SetWindowPos(wrapper, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010 | 0x0040)
        root.after(110, sync)

    sync()


class IncidentApp:
    def __init__(self, root, exe, ledger):
        self.root, self.exe, self.ledger = root, exe, ledger
        self.files, self.rows = [], []
        self.summary = {}
        self.stats = None
        self.dashboard = None
        self.page = ""
        self.queue = Queue()
        self.busy = False
        self.configure_styles()
        self.body = ttk.Frame(root, padding=(15, 10))
        self.body.pack(fill="both", expand=True)
        nav = ttk.Frame(self.body)
        nav.pack(fill="x")
        self.nav = {}
        for page, label in (("files", "导入分析"), ("results", "筛选结果"), ("stats", "统计分析"), ("dashboard", "平安大屏")):
            self.nav[page] = self.button(nav, label, lambda page=page: self.show(page), side="left")
        self.status = tk.StringVar(value="请选择本机警情工作簿。")
        status_bar = ttk.Frame(self.body)
        status_bar.pack(side="bottom", fill="x", pady=(7, 0))
        ttk.Label(status_bar, textvariable=self.status, style="Muted.TLabel").pack(side="left")
        self.progress = ttk.Progressbar(status_bar, mode="determinate", length=150)
        self.progress.pack(side="right")
        self.panel = ttk.Frame(self.body)
        self.panel.pack(fill="both", expand=True, pady=(9, 0))
        self.start = tk.StringVar(value=str(date.today().replace(day=1)))
        self.end = tk.StringVar(value=str(date.today()))
        self.month = tk.StringVar(value=date.today().strftime("%Y-%m"))
        self.station = tk.StringVar(value=ledger.setting("station", "派出所"))
        self.folder = tk.StringVar(value=str(ledger.home / "输出" / "平安大屏"))
        self.show("files")
        root.after(80, self.poll)

    def configure_styles(self):
        self.root.configure(bg=PALETTE["canvas"])
        self.root.option_add("*Font", (FONT, 10))
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=(FONT, 10), background=PALETTE["canvas"], foreground=PALETTE["ink"])
        style.configure("TButton", padding=(12, 6), bordercolor=PALETTE["border"], background=PALETTE["surface"])
        style.map("TButton", background=[("active", PALETTE["heading"])])
        style.configure("Primary.TButton", foreground="white", background=PALETTE["accent"], padding=(12, 6))
        style.map("Primary.TButton", background=[("active", PALETTE["selected"])], foreground=[("disabled", "#c9d3df")])
        style.configure("Title.TLabel", font=(FONT, 17, "bold"))
        style.configure("Muted.TLabel", foreground=PALETTE["muted"])
        style.configure("Treeview", background="white", fieldbackground="white", rowheight=26, bordercolor=PALETTE["border"])
        style.configure("Treeview.Heading", background=PALETTE["heading"], relief="flat", font=(FONT, 10, "bold"))
        style.map("Treeview", background=[("selected", PALETTE["blue"])], foreground=[("selected", "white")])
        style.configure("TNotebook.Tab", padding=(13, 7), background=PALETTE["surface"])
        style.map("TNotebook.Tab", background=[("selected", PALETTE["heading"])])
        style.configure("Horizontal.TProgressbar", background=PALETTE["accent"], troughcolor=PALETTE["heading"])

    def button(self, parent, label, command, *, primary=False, side="left"):
        button = ttk.Button(parent, text=label, command=command, style="Primary.TButton" if primary else "TButton")
        button.pack(side=side, padx=(0, 7), pady=1)
        return button

    def title(self, name):
        head = ttk.Frame(self.panel)
        head.pack(fill="x", pady=(0, 10))
        ttk.Label(head, text=name, style="Title.TLabel").pack(side="left")
        return head

    def tree(self, parent, columns, widths=None):
        outer = ttk.Frame(parent)
        outer.pack(fill="both", expand=True)
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)
        tree = ttk.Treeview(outer, show="headings", columns=columns, selectmode="extended")
        for i, column in enumerate(columns):
            tree.heading(column, text=column)
            tree.column(column, width=widths[i] if widths else 110, minwidth=65, stretch=False)
        y = ttk.Scrollbar(outer, orient="vertical", command=tree.yview)
        x = ttk.Scrollbar(outer, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=y.set, xscrollcommand=x.set)
        tree.grid(row=0, column=0, sticky="nsew")
        y.grid(row=0, column=1, sticky="ns")
        x.grid(row=1, column=0, sticky="ew")
        tree.tag_configure("stripe", background=PALETTE["stripe"])
        return tree

    @staticmethod
    def fill(tree, rows):
        tree.delete(*tree.get_children())
        for n, (identity, values) in enumerate(rows):
            tree.insert("", "end", iid=str(identity), values=values, tags=("stripe",) if n % 2 else ())

    def show(self, page):
        if page == "results" and not self.rows:
            self.status.set("完成导入后会显示筛选结果。")
            return
        self.page = page
        for child in self.panel.winfo_children():
            child.destroy()
        for name, item in self.nav.items():
            item.configure(style="Primary.TButton" if name == page else "TButton")
        getattr(self, "build_" + page)()

    def submit(self, action, handler):
        if self.busy:
            self.status.set("当前任务正在运行。")
            return
        self.busy = True
        self.progress["value"] = 0

        def work():
            try:
                value = action(lambda message, progress: self.queue.put(("progress", (message, progress))))
                self.queue.put(("done", (handler, value)))
            except Exception as error:
                self.queue.put(("error", str(error)))

        Thread(target=work, daemon=True, name="incident-work").start()

    def poll(self):
        try:
            while True:
                kind, value = self.queue.get_nowait()
                if kind == "progress":
                    self.status.set(value[0])
                    self.progress["value"] = value[1]
                elif kind == "done":
                    self.busy = False
                    self.progress["value"] = 100
                    handler, result = value
                    handler(result)
                else:
                    self.busy = False
                    self.progress["value"] = 0
                    self.status.set("操作失败。")
                    messagebox.showerror("警情筛选", value, parent=self.root)
        except Empty:
            pass
        finally:
            self.root.after(80, self.poll)

    def build_files(self):
        head = self.title("导入警情")
        self.button(head, "开始分析", self.analyze, primary=True, side="right")
        actions = ttk.Frame(self.panel)
        actions.pack(fill="x", pady=(0, 7))
        self.button(actions, "添加 Excel", self.add_files)
        self.button(actions, "移除选中", self.remove_files)
        self.button(actions, "清空", lambda: (self.files.clear(), self.refresh_files()))
        self.button(actions, "识别列设置", self.column_setup)
        config = ttk.Frame(self.panel)
        config.pack(fill="x", pady=(0, 8))
        self.button(config, "导入辖区表", self.set_jurisdiction)
        self.button(config, "选择规则 JSON", self.set_rules)
        self.button(config, "恢复默认规则", lambda: (self.ledger.remember("rules", ""), self.refresh_files()))
        self.button(config, "保存默认规则", self.export_rules)
        self.config_status = tk.StringVar()
        ttk.Label(self.panel, textvariable=self.config_status, style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        self.file_table = self.tree(self.panel, ("文件", "位置"), (300, 680))
        self.refresh_files()

    def refresh_files(self):
        self.fill(self.file_table, [(i, (Path(path).name, str(Path(path).parent))) for i, path in enumerate(self.files)])
        jurisdiction = self.ledger.setting("jurisdiction", "")
        rules = self.ledger.setting("rules", "")
        self.config_status.set(f"{len(self.files)} 份工作簿  ·  辖区表 {Path(jurisdiction).name if jurisdiction else '待导入'}"
                               f"  ·  规则 {Path(rules).name if rules else '默认'}")

    def add_files(self):
        files = filedialog.askopenfilenames(parent=self.root, filetypes=FILE_TYPES, title="选择警情工作簿")
        self.files = list(dict.fromkeys([*self.files, *files]))
        self.refresh_files()

    def remove_files(self):
        picked = {int(index) for index in self.file_table.selection()}
        self.files = [path for i, path in enumerate(self.files) if i not in picked]
        self.refresh_files()

    def set_jurisdiction(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=FILE_TYPES, title="选择辖区划分表")
        if path:
            try:
                records = read_jurisdiction(path)
                target = self.ledger.home / ("辖区划分表" + Path(path).suffix.lower())
                with NamedTemporaryFile(dir=self.ledger.home, delete=False) as staged:
                    temporary = Path(staged.name)
                try:
                    copyfile(path, temporary)
                    os.replace(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
                self.ledger.remember("jurisdiction", str(target))
                self.status.set(f"已读取 {len(records)} 条辖区划分。")
                self.refresh_files()
            except Exception as error:
                messagebox.showerror("辖区划分表", str(error), parent=self.root)

    def set_rules(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("JSON", "*.json")], title="选择原生筛选规则")
        if path:
            self.ledger.remember("rules", path)
            self.refresh_files()

    def export_rules(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", parent=self.root, filetypes=[("JSON", "*.json")])
        if path:
            self.submit(lambda progress: save_default_rules(self.exe, path), lambda _: self.status.set("已保存默认规则。"))

    def column_setup(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("导入列映射")
        if not self.root.overrideredirect():
            dialog.transient(self.root)
        frame = ttk.Frame(dialog, padding=15)
        frame.pack(fill="both", expand=True)
        prior = self.ledger.setting("columns", {})
        columns = []
        if self.files:
            try:
                with worksheets(self.files[0]) as sheets:
                    _, rows = next(sheets)
                    for i, row in enumerate(rows):
                        columns.extend(str(cell[0]) for cell in row if isinstance(cell[0], str) and len(cell[0]) <= 24)
                        if i >= 8:
                            break
            except Exception:
                columns = []
        var = {}
        for i, label in enumerate(ALIASES):
            var[label] = tk.StringVar(value=prior.get(label, ""))
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w", padx=(0, 10), pady=3)
            ttk.Combobox(frame, textvariable=var[label], values=list(dict.fromkeys(columns)), width=30).grid(row=i, column=1)
        ttk.Button(frame, text="保存映射", command=lambda: (self.ledger.remember("columns", {
            label: value.get().strip() for label, value in var.items() if value.get().strip()}), dialog.destroy())).grid(
                row=len(var), column=1, sticky="e", pady=(8, 0))

    def analyze(self):
        if not self.files:
            self.status.set("请先添加 Excel 工作簿。")
            return
        files = list(self.files)
        rules = self.ledger.setting("rules", "")
        jurisdiction = self.ledger.setting("jurisdiction", "")
        columns = self.ledger.setting("columns", {})
        self.submit(lambda progress: classify_records(self.exe, self.ledger, files, progress, rules_path=rules,
                    jurisdiction_path=jurisdiction, column_mapping=columns), self.analysis_done)

    def analysis_done(self, result):
        self.rows, self.summary = result
        self.stats = None
        self.show("results")
        skips = sum(not row["报警时间"] for row in self.rows)
        self.status.set(f"已入库 {len(self.rows)} 条。合并重复 {self.summary['duplicate']} 条，其中更新 {self.summary['updated']} 条。"
                        + (f" {skips} 条缺有效时间，不计入期间统计。" if skips else ""))
        prefixes = self.summary["prefixes"]
        if prefixes and messagebox.askyesno("确认清理重复前缀", "下次导入时自动剥离这些前缀？\n" + "、".join(prefixes), parent=self.root):
            self.ledger.remember("prefixes", list(dict.fromkeys([*self.ledger.setting("prefixes", []), *prefixes])))
            self.analyze()

    def build_results(self):
        head = self.title("筛选结果")
        self.button(head, "导出分析 Excel", self.save_results, primary=True, side="right")
        self.button(head, "导入记录", lambda: messagebox.showinfo("导入记录", "\n".join(self.summary["reports"]), parent=self.root), side="right")
        metrics = ttk.Frame(self.panel)
        metrics.pack(fill="x")
        self.counts = tk.StringVar()
        self.categories = tk.StringVar()
        ttk.Label(metrics, textvariable=self.counts, style="Title.TLabel").pack(anchor="w")
        category_text = ttk.Label(metrics, textvariable=self.categories, style="Muted.TLabel")
        category_text.pack(fill="x", anchor="w", pady=(4, 7))
        metrics.bind("<Configure>", lambda event: category_text.configure(wraplength=max(event.width - 12, 250)))
        tabs = ttk.Notebook(self.panel)
        tabs.pack(fill="both", expand=True)
        scoped = (("待复核", "review"), ("建议确认地址", "suggest"), ("未识别地址", "unknown"), ("全部明细", "all"))
        self.result_trees = {}
        for caption, scope in scoped:
            frame = ttk.Frame(tabs, padding=7)
            tabs.add(frame, text=caption)
            actions = ttk.Frame(frame)
            actions.pack(side="bottom", fill="x", pady=(6, 0))
            if scope == "review":
                self.button(actions, "确认选中", lambda: self.apply_review("confirm"))
                self.button(actions, "排除选中", lambda: self.apply_review("exclude"))
                self.button(actions, "改判选中", self.rejudge)
                self.button(actions, "确认全部", lambda: self.apply_review("confirm", all_reviews=True), side="right")
            elif scope in ("suggest", "unknown"):
                self.button(actions, "确认或改派辖区", lambda scope=scope: self.assign_scope(scope))
                if scope == "suggest":
                    self.button(actions, "确认全部建议", self.assign_all)
            self.button(actions, "查看详情", lambda scope=scope: self.show_detail(scope))
            if scope in ("suggest", "unknown"):
                tree = self.tree(frame, ("地址", "警情数", "建议警区", "社区民警", "匹配方式", "置信度"),
                                 (350, 85, 140, 140, 135, 90))
            else:
                tree = self.tree(frame, ("时间", "地址", "内容", "案类", "命中／冲突证据", "警区", "民警"),
                                 (146, 175, 315, 108, 400, 95, 100))
            tree.bind("<Double-Button-1>", lambda event, scope=scope: self.show_detail(scope))
            self.result_trees[scope] = tree
        self.refresh_results()

    def refresh_results(self):
        counts = category_counts(self.rows)
        review = sum(row["待复核"] for row in self.rows)
        suggest = sum(row["地址状态"] == "建议确认" for row in self.rows)
        unlabeled = sum(row["地址状态"] == "未识别" for row in self.rows)
        self.counts.set(f"总警情 {len(self.rows)}    待复核 {review}    建议确认地址 {suggest}    未识别地址 {unlabeled}")
        self.categories.set("   ".join(f"{key} {value}" for key, value in counts.items() if key != "总警情"))
        selectors = {"review": lambda r: r["待复核"], "suggest": lambda r: r["地址状态"] == "建议确认",
                     "unknown": lambda r: r["地址状态"] == "未识别", "all": lambda r: True}
        for scope, tree in self.result_trees.items():
            scoped = [(i, r) for i, r in enumerate(self.rows) if selectors[scope](r)]
            if scope in ("suggest", "unknown"):
                addresses = {}
                for i, row in scoped:
                    address = row["警情地址"]
                    anchor, _, count = addresses.get(address, (i, row, 0))
                    addresses[address] = anchor, row, count + 1
                self.fill(tree, [(i, (address or "未填写", count, row["警区"], row["社区民警"],
                                 row["匹配方式"], f'{row["匹配置信度"]:.0%}' if row["匹配置信度"] else ""))
                                 for address, (i, row, count) in addresses.items()])
            else:
                self.fill(tree, [(i, (r["报警时间"], r["警情地址"], r["事件详情"][:240], r["案类"],
                    "；".join(r["命中依据"] + r["冲突证据"])[:280], r["警区"], r["社区民警"])) for i, r in scoped])

    def selected(self, scope):
        return [self.rows[int(i)] for i in self.result_trees[scope].selection()]

    def apply_review(self, mode, category="", all_reviews=False):
        rows = [r for r in self.rows if r["待复核"]] if all_reviews else self.selected("review")
        if not rows:
            self.status.set("请选择要复核的警情。")
            return
        if all_reviews and not messagebox.askyesno("确认复核", f"确认全部 {len(rows)} 条待复核警情？", parent=self.root):
            return
        self.ledger.review(rows, mode, category)
        self.stats = None
        self.refresh_results()
        self.status.set(f"已更新 {len(rows)} 条警情和累计库。")

    def rejudge(self):
        if not self.selected("review"):
            self.status.set("请选择要改判的警情。")
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("改判案类")
        category = tk.StringVar(value=CATEGORIES[0])
        shared = set.intersection(*(set(row["分类标签"]) for row in self.selected("review")))
        choices = (*CATEGORIES, OTHER, *sorted(shared - set(CATEGORIES) - {OTHER}))
        ttk.Combobox(dialog, state="readonly", textvariable=category, values=choices).pack(padx=16, pady=12)
        ttk.Button(dialog, text="应用改判", command=lambda: (self.apply_review("rejudge", category.get()), dialog.destroy())).pack(pady=(0, 12))

    def show_detail(self, scope):
        rows = self.selected(scope)
        if not rows:
            self.status.set("请选择一条警情。")
            return
        row = rows[0]
        dialog = tk.Toplevel(self.root)
        dialog.title("警情详情")
        dialog.geometry("780x550")
        details = tk.Text(dialog, wrap="word", bg="white", fg=PALETTE["ink"], font=(FONT, 11), padx=12, pady=10)
        details.pack(fill="both", expand=True)
        for name in DETAIL_FIELDS:
            value = row.get(name)
            if value:
                details.insert("end", f"{name}\n{chr(10).join(value) if isinstance(value, list) else value}\n\n")
        details["state"] = "disabled"

    def assign_scope(self, scope):
        selected = self.selected(scope)
        if not selected or not selected[0]["警情地址"]:
            self.status.set("请选择一条包含地址的警情。")
            return
        row = selected[0]
        dialog = tk.Toplevel(self.root)
        dialog.title("确认辖区归属")
        panel = ttk.Frame(dialog, padding=14)
        panel.pack()
        ttk.Label(panel, text=row["警情地址"], wraplength=440).pack(anchor="w", pady=(0, 6))
        zones = self.summary.get("officers", {})
        zone = tk.StringVar(value=row["警区"])
        officer = tk.StringVar(value=row["社区民警"])
        ttk.Label(panel, text="警区").pack(anchor="w")
        zone_picker = ttk.Combobox(panel, textvariable=zone, values=sorted(zones), width=32)
        zone_picker.pack(fill="x", pady=(0, 7))
        ttk.Label(panel, text="社区民警").pack(anchor="w")
        officer_picker = ttk.Combobox(panel, textvariable=officer, values=sorted(zones.get(zone.get(), ())), width=32)
        officer_picker.pack(fill="x", pady=(0, 7))
        zone_picker.bind("<<ComboboxSelected>>", lambda _: officer_picker.configure(values=sorted(zones.get(zone.get(), ()))))

        def save():
            if not zone.get().strip() or not officer.get().strip():
                return
            self.ledger.assign(row["警情地址"], zone.get().strip(), officer.get().strip(), self.rows)
            self.stats = None
            self.refresh_results()
            self.status.set("已更新辖区归属和本机地址别名。")
            dialog.destroy()

        self.button(panel, "确认并记住", save, primary=True)

    def assign_all(self):
        addresses = {r["警情地址"]: (r["警区"], r["社区民警"]) for r in self.rows if r["地址状态"] == "建议确认"}
        if addresses and messagebox.askyesno("批量确认", f"确认 {len(addresses)} 个地址建议并记住归属？", parent=self.root):
            for address, pair in addresses.items():
                self.ledger.assign(address, *pair, self.rows)
            self.stats = None
            self.refresh_results()

    def save_results(self):
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".xlsx", filetypes=EXPORT_TYPES,
                                            initialfile="警情分析结果.xlsx")
        if path:
            rows, summary = deepcopy(self.rows), dict(self.summary)
            self.submit(lambda _: export_incidents(path, rows, summary), lambda _: self.status.set(f"已导出 {path}"))

    def build_stats(self):
        head = self.title("统计分析")
        self.button(head, "导出统计 Excel", self.save_stats, side="right")
        self.button(head, "从 Excel 补录", self.stats_import, side="right")
        self.button(head, "当前结果入库", self.reingest, side="right")
        inputs = ttk.Frame(self.panel)
        inputs.pack(fill="x", pady=(0, 8))
        for label, value in (("起始", self.start), ("结束", self.end)):
            ttk.Label(inputs, text=label).pack(side="left", padx=(0, 5))
            ttk.Entry(inputs, textvariable=value, width=13).pack(side="left", padx=(0, 9))
        self.button(inputs, "生成统计", self.compute, primary=True)
        quick = ttk.Frame(self.panel)
        quick.pack(fill="x", pady=(0, 8))
        for label, which in (("近 7 天", "recent"), ("近 30 天", "recent30"), ("本周", "week"),
                             ("本月", "month"), ("上月", "last"), ("本年", "year")):
            self.button(quick, label, lambda which=which: self.set_period(which))
        selector = ttk.Frame(self.panel)
        selector.pack(fill="x", pady=(0, 8))
        ttk.Label(selector, text="类别").pack(side="left", padx=(0, 5))
        self.stats_category = tk.StringVar(value="总警情")
        self.stats_categories = ttk.Combobox(selector, state="readonly", textvariable=self.stats_category, values=STAT_FIELDS)
        self.stats_categories.pack(side="left", padx=(0, 9))
        self.stats_categories.bind("<<ComboboxSelected>>", lambda _: self.refresh_stats())
        self.button(selector, "填报选中行", self.edit_stat)
        self.stats_table = self.tree(self.panel, ("单位／警区", "社区民警", *PERIOD_LABELS), (200, 145, 105, 105, 105, 105, 105))
        self.stats_table.bind("<Double-Button-1>", lambda _: self.edit_stat())
        self.refresh_stats()

    def set_period(self, which):
        today = date.today()
        previous_end = today.replace(day=1) - timedelta(days=1)
        start = {"recent": today - timedelta(days=6), "recent30": today - timedelta(days=29),
                 "week": today - timedelta(days=today.weekday()), "month": today.replace(day=1),
                 "last": previous_end.replace(day=1), "year": today.replace(month=1, day=1)}[which]
        self.start.set(str(start))
        self.end.set(str(previous_end if which == "last" else today))
        self.compute()

    def compute(self):
        try:
            self.stats = period_stats(self.ledger, self.start.get().strip(), self.end.get().strip())
            self.refresh_stats()
            self.status.set("已生成本期、上期、去年同期统计。")
        except ValueError as error:
            self.status.set(str(error))

    def refresh_stats(self):
        if self.stats:
            _, table, manual = self.stats
            labels = {label for counts in table[0][2:] for label in counts or {}}
            self.stats_categories.configure(values=(*STAT_FIELDS, *sorted(labels - set(STAT_FIELDS))))
            self.fill(self.stats_table, [(i, (*r[:2], *("" if v is None else v for v in stat_values(r, self.stats_category.get(), manual))))
                                             for i, r in enumerate(table)])

    def edit_stat(self):
        selected = self.stats_table.selection()
        if not self.stats or not selected:
            return
        periods, table, manual = self.stats
        zone, officer = table[int(selected[0])][:2]
        category = self.stats_category.get()
        dialog = tk.Toplevel(self.root)
        dialog.title(f"人工填报 · {category}")
        panel = ttk.Frame(dialog, padding=14)
        panel.pack()
        ttk.Label(panel, text=f"{zone} {officer}（留空恢复库内数字）").grid(row=0, columnspan=2, pady=(0, 8))
        entries = []
        for i, label in enumerate(PERIOD_LABELS[:3]):
            ttk.Label(panel, text=label).grid(row=i + 1, column=0, padx=(0, 10))
            value = tk.StringVar(value=manual.get(stat_key(zone, officer, category, i), ""))
            entry = ttk.Entry(panel, textvariable=value)
            if table[int(selected[0])][i + 2] is not None:
                value.set(table[int(selected[0])][i + 2].get(category, 0))
                entry.configure(state="readonly")
            entry.grid(row=i + 1, column=1, pady=3)
            entries.append(value)

        def save():
            updated = dict(manual)
            try:
                for i, value in enumerate(entries):
                    if table[int(selected[0])][i + 2] is not None:
                        continue
                    key = stat_key(zone, officer, category, i)
                    if value.get().strip():
                        count = int(value.get())
                        if count < 0:
                            raise ValueError
                        updated[key] = count
                    else:
                        updated.pop(key, None)
            except ValueError:
                messagebox.showerror("人工填报", "请填写非负整数。", parent=dialog)
                return
            start, end = periods[0]
            self.ledger.remember(f"stats:{start}:{end}:", updated)
            self.stats = periods, table, updated
            self.refresh_stats()
            dialog.destroy()

        ttk.Button(panel, text="保存", command=save).grid(row=4, column=1, sticky="e", pady=(8, 0))

    def stats_import(self):
        files = filedialog.askopenfilenames(parent=self.root, filetypes=FILE_TYPES, title="选择补录警情工作簿")
        if files:
            self.files = list(dict.fromkeys(files))
            self.analyze()

    def reingest(self):
        if self.rows:
            created, refreshed = self.ledger.ingest(self.rows)
            self.compute()
            self.status.set(f"已入库，新增 {created} 条，更新 {refreshed} 条。")
        else:
            self.status.set("请先导入警情。")

    def save_stats(self):
        if not self.stats:
            self.compute()
        if self.stats:
            path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".xlsx", filetypes=EXPORT_TYPES,
                                                initialfile="警情统计.xlsx")
            if path:
                _, table, manual = self.stats
                sources = self.summary.get("sources", self.files)
                self.submit(lambda _: export_statistics(path, table, manual, sources), lambda _: self.status.set(f"已导出 {path}"))

    def build_dashboard(self):
        head = self.title("平安大屏")
        self.button(head, "生成大屏", self.generate_dashboard, primary=True, side="right")
        fields = ttk.Frame(self.panel)
        fields.pack(fill="x", pady=(0, 9))
        for label, value, width in (("单位", self.station, 19), ("月份", self.month, 10), ("输出目录", self.folder, 39)):
            ttk.Label(fields, text=label).pack(side="left", padx=(0, 5))
            ttk.Entry(fields, textvariable=value, width=width).pack(side="left", padx=(0, 9))
        self.button(fields, "浏览", self.browse_folder)
        actions = ttk.Frame(self.panel)
        actions.pack(fill="x", pady=(0, 8))
        self.button(actions, "填报服务台账", self.edit_service)
        self.button(actions, "打开轮播 HTML", lambda: self.open_dashboard(2))
        self.button(actions, "打开 PowerPoint", lambda: self.open_dashboard(1))
        self.button(actions, "打开输出目录", lambda: self.open_dashboard(None))
        self.dashboard_notebook = ttk.Notebook(self.panel)
        self.dashboard_notebook.pack(fill="both", expand=True)
        self.render_preview()

    def browse_folder(self):
        path = filedialog.askdirectory(parent=self.root)
        if path:
            self.folder.set(path)

    def edit_service(self):
        month = self.month.get().strip()
        try:
            date.fromisoformat(month + "-01")
        except ValueError:
            self.status.set("月份格式为 YYYY-MM。")
            return
        prior = self.ledger.setting("service:" + month, {})
        dialog = tk.Toplevel(self.root)
        dialog.title(f"{month} 为民服务台账")
        frame = ttk.Frame(dialog, padding=14)
        frame.pack()
        values = {field: tk.StringVar(value=prior.get(field, "")) for field in LEDGER_FIELDS}
        for i, (name, value) in enumerate(values.items()):
            ttk.Label(frame, text=name).grid(row=i, column=0, sticky="w", padx=(0, 12))
            ttk.Entry(frame, textvariable=value).grid(row=i, column=1, pady=4)

        def save():
            try:
                numbers = {k: float(v.get()) for k, v in values.items() if v.get().strip()}
                if any(not 0 <= n < 1e12 for n in numbers.values()):
                    raise ValueError
            except ValueError:
                messagebox.showerror("服务台账", "请填写有效的非负数。", parent=dialog)
                return
            self.ledger.remember("service:" + month, numbers)
            self.status.set("已保存服务台账。")
            dialog.destroy()

        ttk.Button(frame, text="保存", command=save).grid(row=len(values), column=1, sticky="e", pady=(8, 0))

    def generate_dashboard(self):
        station, month, folder = (item.get().strip() for item in (self.station, self.month, self.folder))
        if not station or not folder:
            self.status.set("请填写单位和输出目录。")
            return
        try:
            date.fromisoformat(month + "-01")
        except ValueError:
            self.status.set("月份格式为 YYYY-MM。")
            return
        self.ledger.remember("station", station)
        self.status.set("正在生成月度大屏。")
        self.submit(lambda _: export_dashboard(folder, self.ledger, station, month), self.dashboard_done)

    def dashboard_done(self, outputs):
        self.dashboard = outputs
        self.status.set(f"已生成 3 张 PNG、PowerPoint 和离线 HTML。{outputs[2].parent}")
        if self.page == "dashboard":
            self.render_preview()

    def render_preview(self):
        for child in self.dashboard_notebook.winfo_children():
            child.destroy()
        self.previews = []
        for i, name in enumerate(("总览", "警区对比", "为民服务")):
            frame = ttk.Frame(self.dashboard_notebook, padding=8)
            self.dashboard_notebook.add(frame, text=name)
            if self.dashboard:
                with Image.open(self.dashboard[0][i]) as image:
                    image.thumbnail((1500, 845))
                    source = image.copy()
                self.previews.append(None)
                preview = ttk.Label(frame)
                preview.place(relx=.5, rely=.5, anchor="center")
                def resize(event, source=source, widget=preview, index=i):
                    if min(event.width, event.height) < 30:
                        return
                    display = source.copy()
                    display.thumbnail((event.width - 16, event.height - 16), Image.Resampling.LANCZOS)
                    self.previews[index] = ImageTk.PhotoImage(display, master=self.root)
                    widget.configure(image=self.previews[index])
                frame.bind("<Configure>", resize)
            else:
                ttk.Label(frame, text="生成后可在这里预览。", style="Muted.TLabel").pack(expand=True)

    def open_dashboard(self, selection):
        if not self.dashboard:
            self.status.set("请先生成大屏。")
            return
        os.startfile(self.dashboard[2].parent if selection is None else self.dashboard[selection])


def main():
    parser = ArgumentParser()
    parser.add_argument("--host", type=int)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--home", type=Path)
    args = parser.parse_args()
    root = tk.Tk()
    root.withdraw()
    root.title("Visual Analysis · 警情分析")
    root.geometry("1160x720")
    app = IncidentApp(root, args.native.resolve(), Ledger(args.home or local_home()))
    try:
        if args.host:
            attach(root, args.host)
        else:
            root.minsize(900, 620)
            root.deiconify()
        root.mainloop()
    except Exception:
        (app.ledger.home / "startup-error.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    return app


if __name__ == "__main__":
    main()
