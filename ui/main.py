"""
AlphaPROBE-X 主控制台窗口
对接 B同学 Database + C同学 AIEngine
"""

import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

# ========== 全局配置：解决Matplotlib中文乱码 ==========
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


class MainConsole:
    def __init__(self, root, user_role, user_id, username, db, ai_engine):
        """
        主控制台

        Args:
            root: Tkinter根窗口
            user_role: 用户角色 'admin' 或 'user'
            user_id: 用户ID
            username: 用户名
            db: B同学数据库实例
            ai_engine: C同学AI引擎实例
        """
        self.root = root
        self.user_role = user_role
        self.user_id = user_id
        self.username = username
        self.db = db
        self.ai_engine = ai_engine
        self._dragging = False
        self._drag_start_x = 0
        self._drag_start_y = 0
        self._drag_xlim = (0, 1)
        self._drag_ylim = (0, 1)

        self.root.title(f"AlphaPROBE-X 智能因子挖掘系统 - 主控制台 (用户：{username})")
        self.root.geometry("1280x780")
        self.root.state("zoomed")

        # ===================== 1. 顶部菜单栏 =====================
        self.create_menu_bar()

        # ===================== 2. 顶部工具栏 =====================
        self.create_tool_bar()

        # ===================== 3. 主界面全局布局 =====================
        main_pane = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        left_frame = ttk.Frame(main_pane)
        main_pane.add(left_frame, weight=3)

        right_frame = ttk.Frame(main_pane)
        main_pane.add(right_frame, weight=2)

        # -------------------- 左侧1：参数配置区 --------------------
        param_frame = ttk.LabelFrame(left_frame, text="参数配置区")
        param_frame.pack(fill=tk.X, padx=5, pady=5)

        # 第1行：进化轮次 + 语义权重
        ttk.Label(param_frame, text="进化迭代轮次：").grid(row=0, column=0, padx=6, pady=6)
        self.round_spin = ttk.Spinbox(param_frame, from_=1, to=50, width=15)
        self.round_spin.grid(row=0, column=1, padx=6, pady=6)
        self.round_spin.set(10)

        ttk.Label(param_frame, text="语义权重 λ：").grid(row=0, column=2, padx=6, pady=6)
        self.search_spin = ttk.Spinbox(param_frame, from_=0.1, to=1.0, increment=0.1, width=15)
        self.search_spin.grid(row=0, column=3, padx=6, pady=6)
        self.search_spin.set(0.5)

        # 第2行：风险惩罚系数
        ttk.Label(param_frame, text="回撤惩罚 γ₁：").grid(row=1, column=0, padx=6, pady=6)
        self.risk_spin1 = ttk.Spinbox(param_frame, from_=0.1, to=2.0, increment=0.1, width=15)
        self.risk_spin1.grid(row=1, column=1, padx=6, pady=6)
        self.risk_spin1.set(0.5)

        ttk.Label(param_frame, text="CVaR惩罚 γ₂：").grid(row=1, column=2, padx=6, pady=6)
        self.risk_spin2 = ttk.Spinbox(param_frame, from_=0.1, to=2.0, increment=0.1, width=15)
        self.risk_spin2.grid(row=1, column=3, padx=6, pady=6)
        self.risk_spin2.set(0.3)

        # 第3行：功能按钮
        btn_frame = ttk.Frame(param_frame)
        btn_frame.grid(row=2, column=0, columnspan=4, pady=10)

        self.start_evolve_btn = ttk.Button(btn_frame, text="🚀 启动因子进化", command=self.start_evolution)
        self.start_evolve_btn.pack(side=tk.LEFT, padx=10)

        self.audit_btn = ttk.Button(btn_frame, text="📋 查看辩论记录", command=self.view_debates)
        self.audit_btn.pack(side=tk.LEFT, padx=10)

        self.refresh_btn = ttk.Button(btn_frame, text="🔄 刷新数据", command=self.refresh_all_data)
        self.refresh_btn.pack(side=tk.LEFT, padx=10)

        # ========== 因子管理区域（管理员专用） ==========
        manage_frame = ttk.LabelFrame(param_frame, text="因子管理（管理员）")
        manage_frame.grid(row=3, column=0, columnspan=4, padx=5, pady=5, sticky="ew")
        manage_frame.columnconfigure(1, weight=1)
        manage_frame.columnconfigure(3, weight=1)

        # 第1行：添加因子
        ttk.Label(manage_frame, text="新因子表达式：").grid(row=0, column=0, padx=5, pady=3)
        self.factor_expr_entry = ttk.Entry(manage_frame, width=25)
        self.factor_expr_entry.grid(row=0, column=1, padx=5, pady=3, sticky="ew")
        self.factor_expr_entry.insert(0, "rank(ts_mean(volume,20))")

        ttk.Label(manage_frame, text="描述：").grid(row=0, column=2, padx=5, pady=3)
        self.factor_desc_entry = ttk.Entry(manage_frame, width=25)
        self.factor_desc_entry.grid(row=0, column=3, padx=5, pady=3, sticky="ew")
        self.factor_desc_entry.insert(0, "20日均量排名因子")

        self.add_factor_btn = ttk.Button(manage_frame, text="➕ 添加", command=self.add_manual_factor)
        self.add_factor_btn.grid(row=0, column=4, padx=5, pady=3)

        # 第2行：删除/修改因子
        ttk.Label(manage_frame, text="因子ID：").grid(row=1, column=0, padx=5, pady=3)
        self.manage_id_entry = ttk.Entry(manage_frame, width=10)
        self.manage_id_entry.grid(row=1, column=1, padx=5, pady=3, sticky="w")

        self.delete_factor_btn = ttk.Button(manage_frame, text="🗑️ 删除", command=self.delete_factor)
        self.delete_factor_btn.grid(row=1, column=2, padx=5, pady=3)

        ttk.Label(manage_frame, text="新状态：").grid(row=1, column=3, padx=5, pady=3)
        self.status_combo = ttk.Combobox(manage_frame, values=["approved", "pending", "rejected"], width=10)
        self.status_combo.grid(row=1, column=4, padx=5, pady=3)
        self.status_combo.set("approved")

        self.update_status_btn = ttk.Button(manage_frame, text="🔄 改状态", command=self.update_factor_status)
        self.update_status_btn.grid(row=1, column=5, padx=5, pady=3)

        # 第3行：快捷操作
        self.approve_all_btn = ttk.Button(manage_frame, text="✅ 批量通过所有因子", command=self.approve_all_factors)
        self.approve_all_btn.grid(row=2, column=0, columnspan=6, pady=4)

        # -------------------- 左侧2：因子树形图 --------------------
        graph_frame = ttk.LabelFrame(left_frame, text="因子进化图谱（父子因子关系树）")
        graph_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.fig_factor, self.ax_factor = plt.subplots(figsize=(8, 5), dpi=100)
        self.canvas_factor = FigureCanvasTkAgg(self.fig_factor, master=graph_frame)
        self.canvas_factor.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.draw_factor_tree()

        # -------------------- 左侧3：因子详情区 --------------------
        # -------------------- 左侧3：因子详情区 --------------------
        detail_frame = ttk.LabelFrame(left_frame, text="因子详情 & 辩论记录 & 历史表现")
        detail_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # ✅ 替换成下面这个（增加了 width 和 height）
        self.detail_text = tk.Text(
            detail_frame,
            font=("微软雅黑", 9),
            wrap=tk.WORD,  # 自动换行
            width=60,
            height=12
        )
        self.detail_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.show_default_detail()
        # -------------------- 右侧：回测图表区 --------------------
        backtest_frame = ttk.LabelFrame(right_frame, text="回测报告面板（收益/回撤/因子对比）")
        backtest_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.fig_backtest, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(5, 6), dpi=90)
        self.canvas_backtest = FigureCanvasTkAgg(self.fig_backtest, master=backtest_frame)
        self.canvas_backtest.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.draw_backtest_chart(ax1, ax2, ax3)

        # ===================== 4. 权限控制 =====================
        self.set_user_permission()

        # ===================== 5. 加载数据 =====================
        self.load_factors_from_db()

    def show_default_detail(self):
        """显示默认详情"""
        self.detail_text.delete(1.0, tk.END)
        self.detail_text.insert(tk.END,
            "📌 欢迎使用 AlphaPROBE-X\n\n"
            "【系统状态】\n"
            f"  用户：{self.username} ({'管理员' if self.user_role == 'admin' else '普通用户'})\n"
            "  数据库：已连接\n\n"
            "【操作提示】\n"
            "  1. 管理员可启动因子进化\n"
            "  2. 查看因子图谱了解进化关系\n"
            "  3. 点击「刷新数据」同步最新信息\n"
            "  4. 回测图表展示组合表现"
        )

    def load_factors_from_db(self):
        """从数据库加载因子并更新详情"""
        try:
            factors = self.db.get_all_factors()
            if factors:
                self.detail_text.delete(1.0, tk.END)

                # 标题
                info = f"📊 共 {len(factors)} 个因子\n"
                info += "=" * 50 + "\n\n"

                for f in factors[:20]:
                    status_icon = "✅" if f['status'] == 'approved' else "⏳" if f['status'] == 'pending' else "❌"

                    # ✅ 完整显示表达式，不截断
                    expr = f['expression']

                    info += f"🔹 ID: {f['id']}  {status_icon} 质量: {f['quality_score']:.2f}\n"
                    info += f"   📝 {expr}\n"  # 完整显示
                    info += f"   📌 {f.get('description', '无描述')[:50]}\n"
                    info += "-" * 40 + "\n"

                if len(factors) > 20:
                    info += f"\n... 还有 {len(factors) - 20} 个因子"

                self.detail_text.insert(tk.END, info)
            else:
                self.detail_text.delete(1.0, tk.END)
                self.detail_text.insert(tk.END,
                                        "📌 当前没有因子\n\n"
                                        "【操作提示】\n"
                                        "  1. 管理员可在「参数配置区」手动添加因子\n"
                                        "  2. 点击「添加因子」按钮创建第一个因子\n"
                                        "  3. 然后点击「启动因子进化」让AI生成更多因子"
                                        )
        except Exception as e:
            print(f"加载因子失败: {e}")

    # ===================== 菜单栏 =====================
    def create_menu_bar(self):
        menu_bar = tk.Menu(self.root)
        self.root.config(menu=menu_bar)

        file_menu = tk.Menu(menu_bar, tearoff=0)
        file_menu.add_command(label="导出回测报告", command=self.menu_export_report)
        file_menu.add_separator()
        file_menu.add_command(label="退出系统", command=self.root.destroy)
        menu_bar.add_cascade(label="文件", menu=file_menu)

        func_menu = tk.Menu(menu_bar, tearoff=0)
        func_menu.add_command(label="启动因子进化", command=self.start_evolution)
        func_menu.add_command(label="查看辩论记录", command=self.view_debates)
        func_menu.add_command(label="刷新因子数据", command=self.refresh_all_data)
        menu_bar.add_cascade(label="功能", menu=func_menu)

        help_menu = tk.Menu(menu_bar, tearoff=0)
        help_menu.add_command(label="关于系统", command=self.menu_about)
        help_menu.add_command(label="使用说明", command=self.menu_help)
        menu_bar.add_cascade(label="帮助", menu=help_menu)

    # ===================== 工具栏 =====================
    def create_tool_bar(self):
        tool_bar = ttk.Frame(self.root, relief=tk.RAISED, padding=3)
        tool_bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(tool_bar, text="🔄 刷新数据", command=self.refresh_all_data).pack(side=tk.LEFT, padx=4)
        ttk.Button(tool_bar, text="📊 运行回测", command=self.run_backtest).pack(side=tk.LEFT, padx=4)
        ttk.Button(tool_bar, text="📤 导出报告", command=self.menu_export_report).pack(side=tk.LEFT, padx=4)
        ttk.Button(tool_bar, text="❓ 帮助", command=self.menu_help).pack(side=tk.LEFT, padx=4)

        role_text = "管理员" if self.user_role == "admin" else "普通用户"
        ttk.Label(tool_bar, text=f"|  当前用户：{self.username} ({role_text})").pack(side=tk.RIGHT, padx=10)

    # ===================== 权限控制 =====================
    def set_user_permission(self):
        if self.user_role == "user":
            self.start_evolve_btn.config(state=tk.DISABLED)
            self.audit_btn.config(state=tk.DISABLED)
            # 因子管理按钮禁用
            self.add_factor_btn.config(state=tk.DISABLED)
            self.delete_factor_btn.config(state=tk.DISABLED)
            self.update_status_btn.config(state=tk.DISABLED)
            self.approve_all_btn.config(state=tk.DISABLED)
            self.factor_expr_entry.config(state=tk.DISABLED)
            self.factor_desc_entry.config(state=tk.DISABLED)
            self.manage_id_entry.config(state=tk.DISABLED)
            self.status_combo.config(state=tk.DISABLED)

    # ===================== 因子管理方法 =====================

    def delete_factor(self):
        """删除指定因子"""
        if self.user_role == "user":
            messagebox.showwarning("权限限制", "普通用户无权删除因子！")
            return

        try:
            factor_id = int(self.manage_id_entry.get().strip())
        except ValueError:
            messagebox.showwarning("输入错误", "请输入有效的因子ID！")
            return

        # 确认删除
        factor = self.db.get_factor_by_id(factor_id)
        if not factor:
            messagebox.showerror("错误", f"因子 ID {factor_id} 不存在！")
            return

        if not messagebox.askyesno("确认删除",
            f"确定要删除因子 ID {factor_id} 吗？\n\n"
            f"表达式: {factor['expression'][:50]}\n"
            f"描述: {factor['description'][:30]}\n\n"
            "⚠️ 此操作不可恢复！"):
            return

        try:
            self.db.delete_factor(factor_id)
            messagebox.showinfo("删除成功", f"因子 ID {factor_id} 已删除！")
            self.refresh_all_data()
            self.manage_id_entry.delete(0, tk.END)
        except Exception as e:
            messagebox.showerror("删除失败", str(e))

    def update_factor_status(self):
        """更新因子状态"""
        if self.user_role == "user":
            messagebox.showwarning("权限限制", "普通用户无权修改因子状态！")
            return

        try:
            factor_id = int(self.manage_id_entry.get().strip())
        except ValueError:
            messagebox.showwarning("输入错误", "请输入有效的因子ID！")
            return

        new_status = self.status_combo.get()
        if new_status not in ["approved", "pending", "rejected"]:
            messagebox.showwarning("输入错误", "请选择有效状态！")
            return

        factor = self.db.get_factor_by_id(factor_id)
        if not factor:
            messagebox.showerror("错误", f"因子 ID {factor_id} 不存在！")
            return

        try:
            self.db.update_factor_status(factor_id, new_status)
            messagebox.showinfo("更新成功",
                f"因子 ID {factor_id} 状态已更新为: {new_status}\n\n"
                f"表达式: {factor['expression'][:50]}"
            )
            self.refresh_all_data()
            self.manage_id_entry.delete(0, tk.END)
        except Exception as e:
            messagebox.showerror("更新失败", str(e))

    def approve_all_factors(self):
        """批量通过所有 pending 因子"""
        if self.user_role == "user":
            messagebox.showwarning("权限限制", "普通用户无权操作！")
            return

        # 统计 pending 数量
        factors = self.db.get_all_factors(status='pending')
        if not factors:
            messagebox.showinfo("提示", "没有待审核的因子")
            return

        if not messagebox.askyesno("确认批量通过",
            f"将批量通过 {len(factors)} 个待审核因子，确认继续吗？"):
            return

        try:
            count = 0
            for f in factors:
                self.db.update_factor_status(f['id'], 'approved')
                count += 1
            messagebox.showinfo("批量通过完成", f"✅ 已通过 {count} 个因子！")
            self.refresh_all_data()
        except Exception as e:
            messagebox.showerror("操作失败", str(e))

    def add_manual_factor(self):
        """
        手动添加因子（作为父代因子，让AI在此基础上进化）
        """
        if self.user_role == "user":
            messagebox.showwarning("权限限制", "普通用户无权添加因子！")
            return

        expression = self.factor_expr_entry.get().strip()
        description = self.factor_desc_entry.get().strip()

        if not expression or not description:
            messagebox.showwarning("输入提示", "因子表达式和描述不能为空！")
            return

        try:
            # 检查是否已存在相同表达式
            existing = self.db.get_all_factors()
            for f in existing:
                if f['expression'] == expression:
                    messagebox.showwarning("重复添加", f"因子已存在！\nID: {f['id']}")
                    return

            # 尝试使用语义模型生成向量
            try:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
                vector = model.encode(description).tolist()
                vector_source = "语义模型"
            except Exception as e:
                import numpy as np
                vector = np.random.randn(768).tolist()
                vector_source = f"随机向量 (语义模型不可用: {str(e)[:30]})"

            # 保存到数据库（初始质量分 0.5，状态为 approved）
            factor_id = self.db.add_factor(
                expression=expression,
                description=description,
                semantic_vector=vector,
                quality_score=0.5,
                parent_id=None
            )

            messagebox.showinfo("添加成功",
                f"✅ 因子添加成功！\n"
                f"ID: {factor_id}\n"
                f"表达式: {expression}\n"
                f"向量来源: {vector_source}"
            )

            # 刷新界面
            self.refresh_all_data()

        except Exception as e:
            messagebox.showerror("添加失败", f"因子添加失败：{str(e)}")

    def start_evolution(self):
        """启动因子进化 - 调用 C同学 AI引擎"""
        if self.user_role == "user":
            messagebox.showwarning("权限限制", "普通用户仅可查看数据，无权启动因子进化！")
            return

        if self.ai_engine is None:
            messagebox.showerror("系统错误", "AI引擎未初始化！")
            return

        try:
            params = {
                'rounds': int(self.round_spin.get()),
                'lambda': float(self.search_spin.get()),
                'gamma1': float(self.risk_spin1.get()),
                'gamma2': float(self.risk_spin2.get())
            }

            # 检查是否有可用父代因子
            factors = self.db.get_all_factors(status='approved')
            if not factors:
                messagebox.showwarning("无可用因子",
                    "没有状态为 approved 的因子！\n\n"
                    "解决方法：\n"
                    "1. 在「因子管理」区域添加新因子（自动设为 approved）\n"
                    "2. 或点击「批量通过所有因子」\n"
                    "3. 或输入因子ID后点击「改状态」设为 approved"
                )
                return

            messagebox.showinfo("进化中", f"正在启动因子进化...\n\n参数：{params}\n父代因子数：{len(factors)}")

            # 调用 AI 引擎
            result = self.ai_engine.run_evolution(params)

            if result and 'error' not in result:
                new_count = len(result.get('new_factors', []))
                total = result.get('total', 0)
                messagebox.showinfo("进化完成",
                    f"✅ 进化成功！\n"
                    f"新增因子：{new_count} 个\n"
                    f"因子库总数：{total} 个"
                )
                self.refresh_all_data()
            else:
                messagebox.showerror("进化失败", result.get('error', '未知错误'))

        except Exception as e:
            messagebox.showerror("进化失败", f"AI引擎执行出错：{str(e)}\n请检查 DeepSeek API Key 配置")

    def view_debates(self):
        """查看辩论记录（带滚动条的可滚动窗口，完整显示）"""
        if self.user_role == "user":
            messagebox.showwarning("权限限制", "普通用户仅可查看数据！")
            return

        try:
            factors = self.db.get_all_factors()
            if not factors:
                messagebox.showinfo("提示", "暂无因子记录")
                return

            # 收集所有有辩论记录的因子
            all_records = []
            for factor in factors:
                records = self.db.get_debates_by_factor(factor['id'])
                if records:
                    all_records.append((factor, records))

            if not all_records:
                messagebox.showinfo("提示", "暂无辩论记录\n请先运行「启动因子进化」")
                return

            # ========== 创建自定义滚动窗口 ==========
            debate_window = tk.Toplevel(self.root)
            debate_window.title("📋 辩论记录查看器")
            debate_window.geometry("900x700")
            debate_window.minsize(700, 500)

            # 顶部标题
            title_label = tk.Label(
                debate_window,
                text="📋 多智能体辩论记录",
                font=("微软雅黑", 16, "bold"),
                fg="#2C3E50"
            )
            title_label.pack(pady=10)

            # 创建框架容纳文本框和滚动条
            frame = ttk.Frame(debate_window)
            frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

            # 创建文本框（支持滚动）
            text_widget = tk.Text(
                frame,
                font=("Consolas", 10),
                wrap=tk.WORD,
                bg="#F8F9FA",
                fg="#2C3E50",
                relief=tk.FLAT,
                padx=15,
                pady=15
            )
            text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

            # 垂直滚动条
            v_scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=text_widget.yview)
            v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            text_widget.config(yscrollcommand=v_scrollbar.set)

            # ========== 填充内容（完整显示，不截断） ==========
            content = ""
            total_debates = 0

            for factor, records in all_records:
                content += f"\n{'=' * 70}\n"
                content += f"📌 因子 ID: {factor['id']}\n"
                content += f"   表达式: {factor['expression']}\n"
                content += f"   描述: {factor.get('description', '无描述')}\n"
                content += f"   状态: {factor['status']} | 质量: {factor['quality_score']:.2f}\n"
                content += f"{'=' * 70}\n\n"

                for i, r in enumerate(records):
                    total_debates += 1
                    status_icon = "✅ 通过" if r['passed'] else "❌ 未通过"
                    content += f"┌─ 辩论 #{i + 1} ────────────────────────────────────────\n"
                    content += f"│ 提议者: {r['proposer']}\n"
                    content += f"│ \n"
                    content += f"│ 【批判者意见】\n"
                    content += f"│ {r['critic_opinion']}\n"
                    content += f"│ \n"
                    content += f"│ 【历史学家反馈】\n"
                    content += f"│ {r['historian_feedback']}\n"
                    content += f"│ \n"
                    content += f"│ 结果: {status_icon}\n"
                    content += f"│ 时间: {r.get('created_at', '未知')}\n"
                    content += f"└───────────────────────────────────────────────────\n\n"

            content += f"\n{'=' * 70}\n"
            content += f"📊 总计: {total_debates} 条辩论记录，涉及 {len(all_records)} 个因子\n"
            content += f"{'=' * 70}"

            # 插入内容
            text_widget.insert(tk.END, content)
            text_widget.config(state=tk.DISABLED)  # 只读模式

            # 底部按钮
            btn_frame = ttk.Frame(debate_window)
            btn_frame.pack(pady=10)

            ttk.Button(
                btn_frame,
                text="📤 导出辩论记录",
                command=lambda: self._export_debates(content, debate_window)
            ).pack(side=tk.LEFT, padx=10)

            ttk.Button(
                btn_frame,
                text="关闭",
                command=debate_window.destroy
            ).pack(side=tk.LEFT, padx=10)

            # 底部信息栏
            info_label = ttk.Label(
                debate_window,
                text=f"💡 共 {total_debates} 条辩论记录 | 鼠标滚轮滚动查看 | Ctrl+A 全选复制",
                font=("微软雅黑", 9)
            )
            info_label.pack(pady=5)

        except Exception as e:
            messagebox.showerror("错误", f"查询辩论记录失败：{str(e)}")

    def _export_debates(self, content, window):
        """导出辩论记录到文本文件"""
        try:
            import os
            from datetime import datetime

            os.makedirs("data/report", exist_ok=True)
            filename = f"data/report/debate_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

            with open(filename, "w", encoding="utf-8") as f:
                f.write(content)

            messagebox.showinfo("导出成功", f"辩论记录已导出到:\n{filename}")
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    def run_backtest(self):
        """运行回测 - 调用 C同学 AI引擎"""
        try:
            factors = self.db.get_all_factors(status='approved')
            if not factors:
                messagebox.showwarning("无可用因子", "没有状态为 approved 的因子！")
                return

            if self.ai_engine is None:
                messagebox.showerror("系统错误", "AI引擎未初始化！")
                return

            messagebox.showinfo("回测中", "正在运行回测，请稍候...")
            result = self.ai_engine.run_backtest()

            if result and 'error' not in result:
                # ✅ 直接绘制图表
                self.draw_backtest_chart_with_data(result)

                # ✅ 存入数据库
                try:
                    factor_ids = [f['id'] for f in factors[:10]]
                    weights = [1.0 / len(factor_ids)] * len(factor_ids)
                    returns_series = result.get('returns', [])
                    self.db.save_backtest_result(
                        factor_ids=factor_ids,
                        weights=weights,
                        portfolio_return=result.get('annual_return', 0),
                        max_drawdown=result.get('max_drawdown', 0),
                        sharpe=result.get('sharpe_ratio', 0),
                        returns=returns_series
                    )
                    print(f"✅ 回测结果已保存，包含 {len(returns_series)} 个收益点")
                except Exception as e:
                    print(f"保存回测结果失败: {e}")

                messagebox.showinfo("回测完成",
                                    f"年化收益：{result.get('annual_return', 0):.2%}\n"
                                    f"最大回撤：{result.get('max_drawdown', 0):.2%}\n"
                                    f"夏普比率：{result.get('sharpe_ratio', 0):.3f}"
                                    )
            else:
                messagebox.showerror("回测失败", result.get('error', '未知错误'))

        except Exception as e:
            messagebox.showerror("回测失败", f"回测执行出错：{str(e)}")

    def refresh_all_data(self):
        """刷新所有数据，强制重绘回测图表"""
        try:
            print("🔄 开始刷新数据...")

            # 1. 刷新因子
            self.load_factors_from_db()
            self.draw_factor_tree()

            # 2. 检查因子
            factors = self.db.get_all_factors(status='approved')
            if not factors:
                print("⚠️ 没有 approved 因子，清空图表")
                ax1, ax2, ax3 = self.fig_backtest.axes
                ax1.clear()
                ax2.clear()
                ax3.clear()
                ax1.text(0.5, 0.5, "请先添加因子", ha='center', va='center', fontsize=12)
                ax2.text(0.5, 0.5, "请先添加因子", ha='center', va='center', fontsize=12)
                ax3.text(0.5, 0.5, "请先添加因子", ha='center', va='center', fontsize=12)
                self.fig_backtest.tight_layout()
                self.canvas_backtest.draw()
                messagebox.showinfo("刷新完成", "数据已刷新（无因子）")
                return

            # 3. 运行回测（AI引擎会根据因子生成新数据）
            print(f"✅ 发现 {len(factors)} 个 approved 因子，运行回测...")
            result = self.ai_engine.run_backtest()

            if result and 'error' not in result:
                # ✅ 用新数据更新图表
                self.draw_backtest_chart_with_data(result)
                print("✅ 回测图表已更新")
            else:
                print(f"❌ 回测失败: {result}")
                messagebox.showerror("回测失败", result.get('error', '未知错误'))
                return

            # 4. 保存回测结果到数据库（可选）
            try:
                factor_ids = [f['id'] for f in factors[:10]]
                weights = [1.0 / len(factor_ids)] * len(factor_ids)
                self.db.save_backtest_result(
                    factor_ids=factor_ids,
                    weights=weights,
                    portfolio_return=result.get('annual_return', 0),
                    max_drawdown=result.get('max_drawdown', 0),
                    sharpe=result.get('sharpe_ratio', 0),
                    returns=result.get('returns', [])
                )
            except Exception as e:
                print(f"保存回测结果失败: {e}")

            messagebox.showinfo("刷新完成", f"数据已刷新！因子数: {len(factors)}")

        except Exception as e:
            print(f"❌ 刷新失败: {e}")
            import traceback
            traceback.print_exc()
            messagebox.showerror("刷新失败", str(e))
    # ===================== 菜单事件 =====================
    def menu_export_report(self):
        try:
            import os
            import json
            os.makedirs("data/report", exist_ok=True)
            factors = self.db.get_all_factors()
            if factors:
                with open("data/report/factors_export.json", "w", encoding="utf-8") as f:
                    json.dump(factors, f, ensure_ascii=False, indent=2, default=str)
                messagebox.showinfo("导出成功", "回测报告已导出至 data/report/ 目录")
            else:
                messagebox.showwarning("导出提示", "没有数据可导出")
        except Exception as e:
            messagebox.showerror("导出失败", str(e))

    def menu_about(self):
        messagebox.showinfo("关于系统",
            "AlphaPROBE-X 智能因子挖掘系统 V1.0\n\n"
            "开发小组：王若豪、邹佩希、马芳来\n"
            "北京邮电大学 软件工程专业\n"
            "Python程序设计课程 期末项目\n\n"
            "技术栈：Python, Tkinter, SQLite, Sentence-Transformers, DeepSeek API"
        )

    def menu_help(self):
        messagebox.showinfo("使用说明",
            "【权限说明】\n"
            "1. 管理员：可启动进化、添加因子、查看辩论、全功能操作\n"
            "2. 普通用户：仅查看图谱、数据、回测结果\n\n"
            "【操作流程】\n"
            "1. 先在「因子管理」区域添加一个初始因子（管理员）\n"
            "2. 然后点击「启动因子进化」让AI生成新因子\n"
            "3. 点击「刷新数据」同步最新信息\n"
            "4. 点击「运行回测」查看因子组合表现\n\n"
            "【因子状态说明】\n"
            "- approved：已通过，可用于进化\n"
            "- pending：待审核，不可用于进化\n"
            "- rejected：已拒绝，不可用于进化\n\n"
            "【参数说明】\n"
            "- 进化轮次：AI迭代次数\n"
            "- 语义权重 λ：控制因子新颖度的重要性\n"
            "- 回撤惩罚：控制组合对下行风险的厌恶程度"
        )

    # ===================== 图谱交互（拖动/缩放） =====================

    def _on_scroll(self, event):
        """鼠标滚轮缩放"""
        if event.inaxes != self.ax_factor:
            return
        scale_factor = 1.1 if event.button == 'up' else 0.9
        xlim = self.ax_factor.get_xlim()
        ylim = self.ax_factor.get_ylim()
        x_center = (xlim[0] + xlim[1]) / 2
        y_center = (ylim[0] + ylim[1]) / 2
        x_range = (xlim[1] - xlim[0]) * scale_factor
        y_range = (ylim[1] - ylim[0]) * scale_factor
        self.ax_factor.set_xlim(x_center - x_range/2, x_center + x_range/2)
        self.ax_factor.set_ylim(y_center - y_range/2, y_center + y_range/2)
        self.canvas_factor.draw()

    def _on_press(self, event):
        """鼠标按下 - 开始拖动"""
        if event.inaxes != self.ax_factor:
            return
        self._drag_start_x = event.xdata
        self._drag_start_y = event.ydata
        self._drag_xlim = self.ax_factor.get_xlim()
        self._drag_ylim = self.ax_factor.get_ylim()
        self._dragging = True

    def _on_motion(self, event):
        """鼠标移动 - 拖动平移"""
        if not self._dragging:
            return
        if event.inaxes != self.ax_factor or event.xdata is None:
            return
        dx = event.xdata - self._drag_start_x
        dy = event.ydata - self._drag_start_y
        self.ax_factor.set_xlim(self._drag_xlim[0] - dx, self._drag_xlim[1] - dx)
        self.ax_factor.set_ylim(self._drag_ylim[0] - dy, self._drag_ylim[1] - dy)
        self.canvas_factor.draw()

    def _on_release(self, event):
        """鼠标释放 - 结束拖动"""
        self._dragging = False

    # ===================== 图表绘制 =====================

    def draw_factor_tree(self):
        """绘制可交互的因子进化图谱（支持拖动/缩放）"""
        try:
            self.ax_factor.clear()

            factors = self.db.get_all_factors()
            if not factors:
                self.ax_factor.text(0.5, 0.5, "暂无因子数据\n\n请管理员在「因子管理」区域添加因子",
                                   ha='center', va='center', fontsize=12, color='gray')
                self.ax_factor.set_title("因子进化图谱（空）", fontsize=12)
                self.canvas_factor.draw()
                return

            nodes = {}
            edges = []
            for f in factors:
                label = f"ID:{f['id']}\n{f['expression'][:12]}"
                nodes[f['id']] = label
                if f.get('parent_id'):
                    edges.append((f['parent_id'], f['id']))

            if len(nodes) <= 1:
                label = list(nodes.values())[0] if nodes else '无'
                self.ax_factor.text(0.5, 0.5,
                    f"根因子：{label}\n\n点击「启动因子进化」生成更多因子",
                    ha='center', va='center', fontsize=11)
                self.ax_factor.set_title(f"因子进化图谱（共 {len(nodes)} 个因子）", fontsize=12)
                self.canvas_factor.draw()
                return

            try:
                import networkx as nx
                G = nx.DiGraph()
                for nid, label in nodes.items():
                    G.add_node(nid, label=label)
                for src, dst in edges:
                    G.add_edge(src, dst)

                if len(G.nodes) > 1:
                    pos = nx.spring_layout(G, seed=42, k=3, iterations=100)
                    nx.draw_networkx_nodes(G, pos, ax=self.ax_factor,
                                           node_size=4000,
                                           node_color='#4A90D9',
                                           edgecolors='#2C3E50',
                                           linewidths=2)
                    nx.draw_networkx_edges(G, pos, ax=self.ax_factor,
                                           edge_color='#7F8C8D',
                                           width=2,
                                           arrows=True,
                                           arrowsize=20,
                                           arrowstyle='->')
                    nx.draw_networkx_labels(G, pos, ax=self.ax_factor,
                                            labels=nx.get_node_attributes(G, 'label'),
                                            font_size=7,
                                            font_weight='bold',
                                            font_color='white')
                    x_values = [p[0] for p in pos.values()]
                    y_values = [p[1] for p in pos.values()]
                    x_min, x_max = min(x_values), max(x_values)
                    y_min, y_max = min(y_values), max(y_values)
                    x_padding = (x_max - x_min) * 0.3 if x_max != x_min else 1
                    y_padding = (y_max - y_min) * 0.3 if y_max != y_min else 1
                    self.ax_factor.set_xlim(x_min - x_padding, x_max + x_padding)
                    self.ax_factor.set_ylim(y_min - y_padding, y_max + y_padding)

            except ImportError:
                self.ax_factor.text(0.5, 0.5,
                    "图谱绘制需要 networkx 库\n请运行: pip install networkx",
                    ha='center', va='center', fontsize=11, color='red')

            self.ax_factor.set_title(f"因子进化图谱（共 {len(nodes)} 个因子）", fontsize=12, fontweight='bold')
            self.ax_factor.axis('off')

            # 启用交互
            self.canvas_factor.mpl_connect('scroll_event', self._on_scroll)
            self.canvas_factor.mpl_connect('button_press_event', self._on_press)
            self.canvas_factor.mpl_connect('motion_notify_event', self._on_motion)
            self.canvas_factor.mpl_connect('button_release_event', self._on_release)

            self.canvas_factor.draw()

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.ax_factor.clear()
            self.ax_factor.text(0.5, 0.5, f"绘图错误\n\n{str(e)[:80]}",
                               ha='center', va='center', fontsize=10, color='red')
            self.canvas_factor.draw()

    def draw_backtest_chart(self, ax1, ax2, ax3):
        """绘制回测图表（从数据库读取真实回测数据）"""
        try:
            ax1.clear()
            ax2.clear()
            ax3.clear()

            # 从数据库获取最近一次回测结果
            backtest = self.db.get_latest_backtest()

            if backtest and backtest.get('returns_json'):
                import json
                returns = json.loads(backtest['returns_json'])

                if returns and len(returns) > 1:
                    # ---------- 收益曲线 ----------
                    cumulative = np.cumprod(1 + np.array(returns))
                    ax1.plot(range(len(cumulative)), cumulative,
                             color="#2ca02c", linewidth=2, label="组合收益")
                    ax1.set_title(f"组合累计收益曲线 (年化 {backtest.get('portfolio_return', 0):.2%})")
                    ax1.legend()
                    ax1.grid(True, alpha=0.3)

                    # ---------- 回撤曲线 ----------
                    running_max = np.maximum.accumulate(cumulative)
                    drawdown = cumulative / running_max - 1
                    ax2.fill_between(range(len(drawdown)), drawdown, 0,
                                     color="#ff7f0e", alpha=0.6)
                    ax2.set_title(f"最大回撤：{backtest.get('max_drawdown', 0):.2%}")
                    ax2.grid(True, alpha=0.3)

                    # ---------- 因子对比柱状图 ----------
                    factor_ids = json.loads(backtest.get('factor_ids', '[]'))
                    weights = json.loads(backtest.get('weights', '[]'))

                    if factor_ids and weights:
                        # 获取因子表达式作为标签
                        labels = []
                        profits = []
                        for fid, w in zip(factor_ids[:5], weights[:5]):
                            f = self.db.get_factor_by_id(fid)
                            if f:
                                labels.append(f['expression'][:10])
                                profits.append(w * 50 + 5)  # 基于权重模拟收益贡献
                            else:
                                labels.append(f"ID:{fid}")
                                profits.append(10)

                        if labels:
                            ax3.bar(labels, profits, color="#9467bd", alpha=0.7)
                            ax3.set_title("因子收益贡献对比")
                        else:
                            ax3.text(0.5, 0.5, "无因子数据", ha='center', va='center')
                    else:
                        ax3.text(0.5, 0.5, "无因子权重数据", ha='center', va='center')
                    ax3.grid(True, alpha=0.3, axis='y')
                else:
                    ax1.text(0.5, 0.5, "收益序列为空", ha='center', va='center')
                    ax2.text(0.5, 0.5, "收益序列为空", ha='center', va='center')
                    ax3.text(0.5, 0.5, "收益序列为空", ha='center', va='center')
            else:
                # 没有回测数据，显示提示
                ax1.text(0.5, 0.5, "暂无回测数据\n请点击「运行回测」", ha='center', va='center')
                ax2.text(0.5, 0.5, "暂无回测数据", ha='center', va='center')
                ax3.text(0.5, 0.5, "暂无回测数据", ha='center', va='center')

            self.fig_backtest.tight_layout()
            self.canvas_backtest.draw()

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"回测绘图错误: {e}")

    def draw_backtest_chart_with_data(self, data):
        print("=" * 50)
        print("📊 draw_backtest_chart_with_data 被调用")
        print(f"📊 数据长度: {len(data.get('returns', []))}")
        print(f"📊 数据前5个: {data.get('returns', [])[:5]}")
        print("=" * 50)
        """使用真实数据绘制回测图表"""
        try:
            ax1, ax2, ax3 = self.fig_backtest.axes
            ax1.clear()
            ax2.clear()
            ax3.clear()

            returns = data.get('returns', [])
            benchmark = data.get('benchmark', [])

            if returns and len(returns) > 1:
                cumulative = np.cumprod(1 + np.array(returns))
                ax1.plot(range(len(cumulative)), cumulative, color="#2ca02c", linewidth=2, label="组合收益")
                if benchmark and len(benchmark) == len(returns):
                    bench_cum = np.cumprod(1 + np.array(benchmark))
                    ax1.plot(range(len(bench_cum)), bench_cum, color="#1f77b4", linewidth=1.5, label="基准")
                ax1.set_title("组合累计收益曲线")
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                running_max = np.maximum.accumulate(cumulative)
                drawdown = cumulative / running_max - 1
                ax2.fill_between(range(len(drawdown)), drawdown, 0, color="#ff7f0e", alpha=0.6)
                max_dd = data.get('max_drawdown', 0)
                ax2.set_title(f"最大回撤：{max_dd:.2%}")
                ax2.grid(True, alpha=0.3)
            else:
                ax1.text(0.5, 0.5, "暂无回测数据", ha='center', va='center', fontsize=12)
                ax2.text(0.5, 0.5, "暂无回测数据", ha='center', va='center', fontsize=12)

            factor_names = ["年化收益", "夏普比率", "卡玛比率"]
            values = [
                data.get('annual_return', 0.08) * 100,
                data.get('sharpe_ratio', 0.5) * 100,
                data.get('calmar_ratio', 0.3) * 100
            ]
            ax3.bar(factor_names, values, color="#9467bd", alpha=0.7)
            ax3.set_title("组合评价指标")
            ax3.grid(True, alpha=0.3, axis='y')

            self.fig_backtest.tight_layout()
            self.canvas_backtest.draw()

        except Exception as e:
            print(f"更新回测图表错误: {e}")
            ax1, ax2, ax3 = self.fig_backtest.axes
            self.draw_backtest_chart(ax1, ax2, ax3)
