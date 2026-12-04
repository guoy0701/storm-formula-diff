#!/usr/bin/env python3
"""storm-formula-diff：新旧暴雨强度公式对比、既有雨水管渠按新公式复核、公式参数拟合与精度检验。

四个子命令：
  compare  新旧公式逐历时、逐重现期对比雨强，算出旧公式下 P 年一遇的雨强在新公式下相当于几年一遇；
  recheck  按 GB 50014-2021 推理公式法（4.1.7 Qs=qψF、4.1.11 t=t1+t2、满管流）逐段算现有管渠
           能抵御几年一遇，分别用旧公式和新公式算，列出低于设防标准的管段；
  fit      从 P-i-t 雨强表拟合总公式 q=A(1+C·lgP)/(t+b)^n，按附录 B.0.5 检验 2～20 年平均绝对/相对均方差；
  chicago  按《城市暴雨强度公式编制和设计暴雨雨型确定技术导则》（2014）的芝加哥法生成设计雨型。

只用 Python 3.8+ 标准库。本工具只做计算，公式参数以当地住建、气象部门正式发布的文件为准。
"""
import argparse
import csv
import json
import math
import os
import re
import sys

__version__ = '0.1.0'

K167 = 167.0          # q[L/(s·hm²)] = 167 · i[mm/min]
DEF_T = [5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180]       # 附录 B.0.2 的 11 个历时
DEF_P = [2, 3, 5, 10, 20, 30, 50, 100]


# ---------------------------------------------------------------- 重现期换算
def e2m(T):
    """非年最大值法（年多个样法）重现期 T → 年最大值法重现期 P：P = 1/(1-exp(-1/T))。"""
    return 1.0 / (1.0 - math.exp(-1.0 / T))


def m2e(P):
    """年最大值法重现期 P → 非年最大值法重现期 T：T = 1/ln(P/(P-1))，要求 P>1。"""
    if P <= 1:
        raise ValueError('年最大值法重现期必须大于 1 年才能换算')
    return 1.0 / math.log(P / (P - 1.0))


# ---------------------------------------------------------------- 公式
class Formula:
    """暴雨强度公式。内部统一用 q（L/(s·hm²)）。

    kind='total'  总公式  q = A(1+C·lgP)/(t+b)^n
    kind='single' 分重现期公式  每个 P 一组 q = A_P/(t+b_P)^n_P，P 之间按 lgP 线性插值 ln q
    convert='e2m' 表示发布文件要求“重现期修正”：用户给的设计重现期先按 e2m 换算后再代入公式。
    """

    def __init__(self, name='', kind='total', A=None, C=0.0, b=0.0, n=1.0, rows=None,
                 convert='none', t_range=None, source=''):
        self.name, self.kind = name, kind
        self.A, self.C, self.b, self.n = A, C, b, n
        self.rows = sorted(rows or [], key=lambda r: r[0])
        if convert not in ('none', 'e2m'):
            raise ValueError('convert 只能是 none 或 e2m')
        self.convert = convert
        self.t_range = t_range
        self.source = source
        if kind == 'total':
            if A is None or A <= 0 or n <= 0:
                raise ValueError(f'{name}：总公式参数 A、n 必须为正')
        elif kind == 'single':
            if len(self.rows) < 1:
                raise ValueError(f'{name}：分重现期公式至少要一行')
        else:
            raise ValueError('kind 只能是 total 或 single')

    # 用户给的设计重现期 → 代入公式的 P
    def p_in(self, T):
        return e2m(T) if self.convert == 'e2m' else float(T)

    def p_out(self, P):
        return m2e(P) if self.convert == 'e2m' else P

    def q(self, t, T):
        """设计重现期 T（用户口径）、历时 t（min）下的暴雨强度 q。"""
        if t <= 0 or T <= 0:
            raise ValueError('历时和重现期必须为正')
        P = self.p_in(T)
        if self.kind == 'total':
            f = 1.0 + self.C * math.log10(P)
            if f <= 0:
                return 0.0
            return self.A * f / (t + self.b) ** self.n
        return self._q_single(t, P)

    def i(self, t, T):
        return self.q(t, T) / K167

    def _q_one(self, row, t):
        _, A, b, n = row
        return A / (t + b) ** n

    def _q_single(self, t, P):
        rows = self.rows
        if len(rows) == 1:
            return self._q_one(rows[0], t)
        x = math.log10(P)
        # 找相邻两行；超出范围用最近两行外推
        lo, hi = rows[0], rows[1]
        for k in range(len(rows) - 1):
            lo, hi = rows[k], rows[k + 1]
            if P <= hi[0]:
                break
        x0, x1 = math.log10(lo[0]), math.log10(hi[0])
        y0, y1 = math.log(self._q_one(lo, t)), math.log(self._q_one(hi, t))
        return math.exp(y0 + (y1 - y0) * (x - x0) / (x1 - x0))

    def solve_T(self, t, q_target, lo=0.05, hi=100.0):
        """反算：历时 t 下雨强等于 q_target 时的设计重现期（用户口径）。

        返回 (值, 标志)；标志为 '' / '<' / '>' 表示正常或落在 [lo, hi] 之外。"""
        if q_target <= 0:
            return lo, '<'
        if self.kind == 'total':
            base = self.A / (t + self.b) ** self.n
            if self.C == 0:
                return (hi, '>') if q_target >= base else (lo, '<')
            lg = (q_target / base - 1.0) / self.C
            P = 10 ** lg if lg < 30 else float('inf')
            if self.convert == 'e2m' and P <= 1.0:
                return lo, '<'
            T = self.p_out(P) if P != float('inf') else float('inf')
        else:
            T = self._bisect(t, q_target, lo, hi)
            if T is None:
                return (lo, '<') if self.q(t, lo) > q_target else (hi, '>')
        if T < lo:
            return lo, '<'
        if T > hi:
            return hi, '>'
        return T, ''

    def _bisect(self, t, q_target, lo, hi):
        f = lambda T: self.q(t, T) - q_target
        if f(lo) > 0 or f(hi) < 0:
            return None
        a, b = math.log(lo), math.log(hi)
        for _ in range(100):
            m = (a + b) / 2
            if f(math.exp(m)) > 0:
                b = m
            else:
                a = m
        return math.exp((a + b) / 2)

    def describe(self):
        tag = '（重现期按 P=1/(1-e^(-1/T)) 修正后代入）' if self.convert == 'e2m' else ''
        if self.kind == 'total':
            return f'q = {self.A:g}(1+{self.C:g}·lgP)/(t+{self.b:g})^{self.n:g}{tag}'
        parts = [f'P={r[0]:g}: q={r[1]:g}/(t+{r[2]:g})^{r[3]:g}' for r in self.rows]
        return '分重现期公式 ' + '；'.join(parts) + tag

    def to_dict(self):
        d = {'name': self.name, 'kind': self.kind, 'unit': 'q', 'convert': self.convert, 'source': self.source}
        if self.kind == 'total':
            d.update(A=self.A, C=self.C, b=self.b, n=self.n)
        else:
            d['rows'] = [{'P': r[0], 'A': r[1], 'b': r[2], 'n': r[3]} for r in self.rows]
        if self.t_range:
            d['t_range'] = self.t_range
        return d


_NUM = r'([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)'


def parse_formula_text(text, name=''):
    """解析一行公式文字，例如
    q=2795.883(1+0.490lgP)/(t+19.757)^0.642
    q=167*12.5(1+0.8lgP)/(t+10)^0.7      （167A1 写法）
    i=14.2(1+0.6lgP)/(t+8)^0.65           （i 单位 mm/min，自动乘 167）
    末尾可加 ;e2m 表示需要重现期修正。"""
    s = text.strip().replace(' ', '').replace('×', '*').replace('∗', '*').replace('（', '(').replace('）', ')')
    convert = 'none'
    if s.lower().endswith(';e2m'):
        convert, s = 'e2m', s[:-4]
    unit = 'q'
    m = re.match(r'^([qi])=', s)
    if m:
        unit, s = m.group(1), s[2:]
    mult = 1.0
    m = re.match(r'^167\*', s)
    if m:
        mult, s = K167, s[4:]
        if unit == 'i':
            raise ValueError('i= 的公式不要再写 167')
    pat = r'^' + _NUM + r'\*?\(1\+' + _NUM + r'\*?lgP\)/\(t\+' + _NUM + r'\)\^' + _NUM + r'$'
    m = re.match(pat, s, re.I)
    if not m:
        raise ValueError(f'看不懂公式：{text}（支持 q=A(1+ClgP)/(t+b)^n、q=167*A1(...)、i=A1(...)）')
    A, C, b, n = (float(x) for x in m.groups())
    A *= mult
    if unit == 'i':
        A *= K167
    return Formula(name=name or text, kind='total', A=A, C=C, b=b, n=n, convert=convert)


def load_formula(arg, name=''):
    """arg 可以是 JSON 文件路径，也可以是一行公式文字。"""
    if os.path.isfile(arg):
        with open(arg, encoding='utf-8-sig') as f:
            d = json.load(f)
        unit = d.get('unit', 'q')
        k = K167 if unit == 'i' else 1.0
        if 'text' in d:
            fm = parse_formula_text(d['text'], d.get('name', name))
            fm.convert = d.get('convert', fm.convert)
            fm.source, fm.t_range = d.get('source', ''), d.get('t_range')
            return fm
        if d.get('kind', 'total') == 'total':
            return Formula(name=d.get('name', name), kind='total', A=float(d['A']) * k, C=float(d.get('C', 0)),
                           b=float(d.get('b', 0)), n=float(d['n']), convert=d.get('convert', 'none'),
                           t_range=d.get('t_range'), source=d.get('source', ''))
        rows = [(float(r['P']), float(r['A']) * k, float(r.get('b', 0)), float(r['n'])) for r in d['rows']]
        return Formula(name=d.get('name', name), kind='single', rows=rows, convert=d.get('convert', 'none'),
                       t_range=d.get('t_range'), source=d.get('source', ''))
    return parse_formula_text(arg, name)


# ---------------------------------------------------------------- compare
def compare(old, new, ts=None, ps=None):
    ts, ps = ts or DEF_T, ps or DEF_P
    rows = []
    for t in ts:
        for T in ps:
            qo, qn = old.q(t, T), new.q(t, T)
            teq, flag = new.solve_T(t, qo)
            rows.append({'t': t, 'T': T, 'q_old': qo, 'q_new': qn, 'i_old': qo / K167, 'i_new': qn / K167,
                         'H_old': qo / K167 * t, 'H_new': qn / K167 * t,
                         'change_pct': (qn / qo - 1) * 100 if qo else float('nan'),
                         'T_eq_new': teq, 'T_eq_flag': flag})
    return rows


def fmt_T(v, flag=''):
    if flag == '>':
        return f'>{v:g}'
    if flag == '<':
        return f'<{v:g}'
    return f'{v:.2f}' if v < 10 else f'{v:.1f}'


def compare_report(old, new, rows, title=''):
    ts = sorted({r['t'] for r in rows})
    ps = sorted({r['T'] for r in rows})
    by = {(r['t'], r['T']): r for r in rows}
    L = [f'# 新旧暴雨强度公式对比{("：" + title) if title else ""}', '',
         f'- 旧公式：{old.name}  \n  {old.describe()}' + (f'  \n  来源：{old.source}' if old.source else ''),
         f'- 新公式：{new.name}  \n  {new.describe()}' + (f'  \n  来源：{new.source}' if new.source else ''),
         '- 单位：q 为 L/(s·hm²)，i 为 mm/min，q = 167i。表中“重现期”是设计人员填的设计重现期；'
         '公式标了“重现期修正”的，先换算再代入。', '']
    L += ['## 一、暴雨强度 q 对比（上行新、下行旧）', '',
          '| 历时 min | 公式 | ' + ' | '.join(f'P={p:g}' for p in ps) + ' |',
          '|---|---|' + '---|' * len(ps)]
    for t in ts:
        L.append(f'| {t:g} | 新 | ' + ' | '.join(f'{by[(t, p)]["q_new"]:.2f}' for p in ps) + ' |')
        L.append(f'|  | 旧 | ' + ' | '.join(f'{by[(t, p)]["q_old"]:.2f}' for p in ps) + ' |')
    L += ['', '## 二、新公式比旧公式增减（%）', '',
          '| 历时 min | ' + ' | '.join(f'P={p:g}' for p in ps) + ' |', '|---|' + '---|' * len(ps)]
    for t in ts:
        L.append(f'| {t:g} | ' + ' | '.join(f'{by[(t, p)]["change_pct"]:+.1f}' for p in ps) + ' |')
    L += ['', '## 三、旧公式 P 年一遇的雨强，在新公式下相当于几年一遇', '',
          '按旧公式设计的管渠，能排的雨强不变；换成新公式后，它对应的重现期就是下表的值。小于原设计重现期，'
          '说明同样的管子按新公式算达不到原标准。', '',
          '| 历时 min | ' + ' | '.join(f'原 P={p:g}' for p in ps) + ' |', '|---|' + '---|' * len(ps)]
    for t in ts:
        L.append(f'| {t:g} | ' + ' | '.join(fmt_T(by[(t, p)]['T_eq_new'], by[(t, p)]['T_eq_flag']) for p in ps) + ' |')
    ch = [r['change_pct'] for r in rows if r['T'] <= 20 and not math.isnan(r['change_pct'])]
    if ch:
        L += ['', f'**2～20 年范围内，新公式雨强比旧公式变化 {min(ch):+.1f}% ～ {max(ch):+.1f}%。**']
    for f in (old, new):
        if f.t_range:
            out = [t for t in ts if t < f.t_range[0] or t > f.t_range[1]]
            if out:
                L.append(f'\n注意：{f.name} 的适用历时是 {f.t_range[0]}～{f.t_range[1]} min，表中 {out} min 已超出，仅供参考。')
    L += ['', '---', f'storm-formula-diff {__version__} 生成。只做计算，公式以当地正式发布文件为准。']
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- recheck（推理公式法管渠复核）
def full_flow(shape, D, B, H, slope, nman):
    """满管流流速 v(m/s)、流量 Q(L/s)。slope 为坡度（小数，如 0.002）。"""
    if shape == 'circle':
        area = math.pi * D * D / 4
        R = D / 4
    else:
        area = B * H
        R = B * H / (2 * (B + H))
    v = (1.0 / nman) * R ** (2.0 / 3) * math.sqrt(slope)
    return v, v * area * 1000.0


def _f(row, key, default=None, cast=float):
    v = (row.get(key) or '').strip()
    if v == '':
        if default is None:
            raise ValueError(f'缺少“{key}”')
        return default
    return cast(v)


def load_pipes(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    pipes = {}
    order = []
    for k, r in enumerate(rows, 2):
        try:
            pid = (r.get('管段编号') or '').strip()
            if not pid:
                raise ValueError('缺少“管段编号”')
            if pid in pipes:
                raise ValueError(f'管段编号 {pid} 重复')
            D = _f(r, '管径mm', 0.0) / 1000
            B = _f(r, '渠宽mm', 0.0) / 1000
            H = _f(r, '渠高mm', 0.0) / 1000
            if D <= 0 and (B <= 0 or H <= 0):
                raise ValueError('圆管填“管径mm”，矩形渠填“渠宽mm”“渠高mm”')
            slope = _f(r, '坡度‰') / 1000
            if slope <= 0:
                raise ValueError('坡度必须为正（单位 ‰）')
            psi = _f(r, '径流系数')
            if not 0 < psi <= 1:
                raise ValueError('径流系数应在 0～1 之间（4.1.8：计算值大于 1 按 1 取）')
            p = {
                'id': pid, 'down': (r.get('下游管段') or '').strip(),
                'F': _f(r, '本段汇水面积hm2', 0.0), 'psi': psi,
                't1': _f(r, '地面集水时间min', 0.0), 'L': _f(r, '长度m'),
                'shape': 'circle' if D > 0 else 'box', 'D': D, 'B': B, 'H': H, 'S': slope,
                'nman': _f(r, '粗糙系数', 0.013), 'std': _f(r, '设防重现期', 0.0),
                'road': (r.get('所在道路') or '').strip(),
            }
        except ValueError as e:
            raise ValueError(f'{path} 第 {k} 行：{e}')
        pipes[pid] = p
        order.append(pid)
    for p in pipes.values():
        if p['down'] and p['down'] not in pipes:
            raise ValueError(f'管段 {p["id"]} 的下游管段 {p["down"]} 不在表里')
    return pipes, order


def topo(pipes, order):
    ups = {pid: [] for pid in pipes}
    for p in pipes.values():
        if p['down']:
            ups[p['down']].append(p['id'])
    seen, out, state = set(), [], {}

    def visit(pid, stack):
        if state.get(pid) == 1:
            raise ValueError('管网有环：' + ' → '.join(stack + [pid]))
        if state.get(pid) == 2:
            return
        state[pid] = 1
        for u in ups[pid]:
            visit(u, stack + [pid])
        state[pid] = 2
        out.append(pid)

    for pid in order:
        visit(pid, [])
    return out, ups


def recheck(pipes, order, old, new, t1_default=10.0, std_default=3.0, hi=100.0):
    seq, ups = topo(pipes, order)
    res = {}
    for pid in seq:
        p = pipes[pid]
        v, Qcap = full_flow(p['shape'], p['D'], p['B'], p['H'], p['S'], p['nman'])
        F = p['F'] + sum(res[u]['F_cum'] for u in ups[pid])
        psiF = p['psi'] * p['F'] + sum(res[u]['psiF'] for u in ups[pid])
        t1 = p['t1'] if p['t1'] > 0 else t1_default
        t = max([t1] + [res[u]['t'] + res[u]['t2'] for u in ups[pid]])
        upstream_path = not ups[pid]
        t2 = p['L'] / v / 60.0
        r = {'id': pid, 'down': p['down'], 'road': p['road'], 'F_cum': F, 'psiF': psiF,
             'psi_cum': psiF / F if F > 0 else 0.0, 't': t, 't2': t2, 'v': v, 'Qcap': Qcap,
             'std': p['std'] if p['std'] > 0 else std_default, 'head': upstream_path,
             'size': f'D{p["D"] * 1000:g}' if p['shape'] == 'circle' else f'{p["B"] * 1000:g}×{p["H"] * 1000:g}'}
        r['q_cap'] = Qcap / psiF if psiF > 0 else float('inf')
        for key, fm in (('old', old), ('new', new)):
            if fm is None:
                continue
            if psiF <= 0:
                r[f'T_{key}'], r[f'T_{key}_flag'] = hi, '>'
            else:
                r[f'T_{key}'], r[f'T_{key}_flag'] = fm.solve_T(t, r['q_cap'], hi=hi)
            r[f'Q_{key}'] = fm.q(t, r['std']) * psiF
            r[f'ok_{key}'] = (r[f'T_{key}'] >= r['std'] - 1e-9) or r[f'T_{key}_flag'] == '>'
        r['warn'] = []
        if F > 200:
            r['warn'].append('累计汇水面积大于 2km²，4.1.7 要求考虑时空分布不均和管网汇流过程，宜用模型法复核')
        if v < 0.75:
            r['warn'].append(f'满流流速 {v:.2f} m/s 低于 0.75 m/s（GB 50014 雨水管道满管流最小设计流速），易淤积')
        res[pid] = r
    return [res[pid] for pid in order]


def recheck_report(results, old, new, title='', std_default=3.0):
    L = [f'# 雨水管渠按新旧暴雨强度公式复核{("：" + title) if title else ""}', '',
         f'- 新公式：{new.name}：{new.describe()}']
    if old:
        L.append(f'- 旧公式：{old.name}：{old.describe()}')
    L += [f'- 方法：GB 50014-2021 推理公式法。Qs = q·ψ·F（4.1.7），t = t1 + t2（4.1.11），按满管重力流（表 4.1.3 注 2）、'
          f'曼宁公式算过流能力；t2 沿上游最长路径累加；综合径流系数按面积加权。没填设防重现期的管段按 {std_default:g} 年。',
          '- “能抵御”是指管段满流能力刚好等于设计流量时对应的重现期。', '']
    bad_new = [r for r in results if not r.get('ok_new', True)]
    worse = [r for r in results if old and r.get('ok_old') and not r.get('ok_new')]
    L.append(f'**{len(results)} 段管渠，按新公式有 {len(bad_new)} 段达不到设防标准'
             + (f'，其中 {len(worse)} 段按旧公式是达标的（换公式后新增不达标）' if old else '') + '。**')
    L += ['', '| 管段 | 道路 | 断面 | 累计面积 hm² | ψ | t min | 满流 v m/s | 满流 Q L/s | 设防 P | '
          + ('旧公式能抵御 | ' if old else '') + '新公式能抵御 | 结论 |',
          '|---|---|---|---|---|---|---|---|---|' + ('---|' if old else '') + '---|---|']
    for r in results:
        if not r.get('ok_new', True):
            verdict = '新增不达标' if old and r.get('ok_old') else '不达标'
        else:
            verdict = '达标'
        L.append(f'| {r["id"]} | {r["road"]} | {r["size"]} | {r["F_cum"]:.2f} | {r["psi_cum"]:.2f} | {r["t"]:.1f} | '
                 f'{r["v"]:.2f} | {r["Qcap"]:.0f} | {r["std"]:g} | '
                 + (f'{fmt_T(r["T_old"], r["T_old_flag"])} | ' if old else '')
                 + f'{fmt_T(r["T_new"], r["T_new_flag"])} | {verdict} |')
    warns = [(r['id'], w) for r in results for w in r['warn']]
    if warns:
        L += ['', '## 提示', ''] + [f'- {pid}：{w}' for pid, w in warns]
    L += ['', '---', f'storm-formula-diff {__version__} 生成。只做初步复核，不考虑压力流、下游顶托、检查井局部损失和'
          '实测淤积；正式结论要结合管网普查和模型法复核。']
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- fit（拟合与精度检验）
def load_itp(path, unit='i', convert='none'):
    """P-i-t 表：第一列重现期，表头其余列为历时（min）。convert='e2m' 时第一列按设计重现期 T 理解，换算成 P 再拟合。"""
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    ts = [float(x) for x in rows[0][1:]]
    data = []
    for r in rows[1:]:
        P = float(r[0])
        if convert == 'e2m':
            P = e2m(P)
        for t, v in zip(ts, r[1:]):
            if v.strip():
                val = float(v)
                data.append((P, t, val if unit == 'i' else val / K167))
    if len(data) < 5:
        raise ValueError('雨强表数据点太少')
    return data


def _solve(M, y):
    n = len(y)
    A = [row[:] + [y[k]] for k, row in enumerate(M)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        if abs(A[piv][c]) < 1e-300:
            raise ValueError('矩阵奇异')
        A[c], A[piv] = A[piv], A[c]
        for r in range(n):
            if r != c:
                f = A[r][c] / A[c][c]
                for k in range(c, n + 1):
                    A[r][k] -= f * A[c][k]
    return [A[k][n] / A[k][k] for k in range(n)]


def _model_i(p, P, t):
    A1, C, b, n = p
    return A1 * (1 + C * math.log10(P)) / (t + b) ** n


def _initial(data):
    """导则 5.1.1 的“数值逼近法”给初值：扫 b，分重现期回归 ln i 对 ln(t+b)，再回归 A_P 对 lgP。"""
    Ps = sorted({d[0] for d in data})
    best = None
    for b10 in range(0, 601, 5):
        b = b10 / 10.0
        xs, ys, grp = [], [], []
        for P, t, i in data:
            xs.append(math.log(t + b)); ys.append(math.log(i)); grp.append(P)
        # 共同斜率 -n、各重现期各自截距
        mx = {P: 0.0 for P in Ps}; my = {P: 0.0 for P in Ps}; cnt = {P: 0 for P in Ps}
        for x, y, g in zip(xs, ys, grp):
            mx[g] += x; my[g] += y; cnt[g] += 1
        for g in Ps:
            mx[g] /= cnt[g]; my[g] /= cnt[g]
        sxy = sum((x - mx[g]) * (y - my[g]) for x, y, g in zip(xs, ys, grp))
        sxx = sum((x - mx[g]) ** 2 for x, g in zip(xs, grp))
        if sxx <= 0:
            continue
        n = -sxy / sxx
        AP = {g: math.exp(my[g] + n * mx[g]) for g in Ps}
        if len(Ps) >= 2:
            X = [math.log10(g) for g in Ps]; Y = [AP[g] for g in Ps]
            xm, ym = sum(X) / len(X), sum(Y) / len(Y)
            sl = sum((x - xm) * (y - ym) for x, y in zip(X, Y)) / sum((x - xm) ** 2 for x in X)
            A1 = ym - sl * xm
            C = sl / A1 if A1 > 0 else 0.0
        else:
            A1, C = AP[Ps[0]], 0.0
        if A1 <= 0:
            continue
        p = (A1, C, b, n)
        sse = sum((_model_i(p, P, t) - i) ** 2 for P, t, i in data)
        if best is None or sse < best[0]:
            best = (sse, p)
    return best[1]


def fit_total(data, iters=200):
    """高斯—牛顿（带阻尼，即 Levenberg–Marquardt）拟合 i = A1(1+C·lgP)/(t+b)^n，最小化绝对误差平方和。"""
    p = list(_initial(data))
    lam = 1e-3

    def sse(q):
        try:
            return sum((_model_i(q, P, t) - i) ** 2 for P, t, i in data)
        except (ValueError, ZeroDivisionError, OverflowError):
            return float('inf')

    cur = sse(p)
    for _ in range(iters):
        J, r = [], []
        for P, t, i in data:
            row = []
            for k in range(4):
                h = 1e-6 * max(abs(p[k]), 1e-3)
                q = p[:]; q[k] += h
                row.append((_model_i(q, P, t) - _model_i(p, P, t)) / h)
            J.append(row); r.append(i - _model_i(p, P, t))
        JTJ = [[sum(J[m][a] * J[m][c] for m in range(len(J))) for c in range(4)] for a in range(4)]
        JTr = [sum(J[m][a] * r[m] for m in range(len(J))) for a in range(4)]
        improved = False
        for _ in range(20):
            M = [[JTJ[a][c] * (1 + lam if a == c else 1) for c in range(4)] for a in range(4)]
            try:
                d = _solve(M, JTr)
            except ValueError:
                lam *= 10
                continue
            q = [p[k] + d[k] for k in range(4)]
            if q[2] <= -min(t for _, t, _ in data) + 0.01:
                lam *= 10
                continue
            s = sse(q)
            if s < cur:
                p, lam, improved = q, lam / 3, True
                rel = (cur - s) / cur if cur else 0
                cur = s
                break
            lam *= 10
        if not improved or rel < 1e-14:
            break
    return tuple(p)


def precision(data, p, Pmin=2, Pmax=20):
    """附录 B.0.5：重现期 2～20 年的平均绝对均方差（mm/min）和平均相对均方差（%）。

    绝对 = sqrt(Σ(i公式 - i表)² / N)；相对给两种常见算法：
      rel_rms  = sqrt(Σ((i公式 - i表)/i表)² / N) × 100%（导则式 5 的常见写法）
      rel_mean = 绝对均方差 / i表平均值 × 100%"""
    sub = [(P, t, i) for P, t, i in data if Pmin - 1e-9 <= P <= Pmax + 1e-9]
    if not sub:
        return None
    N = len(sub)
    abs_ = math.sqrt(sum((_model_i(p, P, t) - i) ** 2 for P, t, i in sub) / N)
    rel = math.sqrt(sum(((_model_i(p, P, t) - i) / i) ** 2 for P, t, i in sub) / N) * 100
    mean_i = sum(i for _, _, i in sub) / N
    by_P = {}
    for P in sorted({d[0] for d in sub}):
        pts = [(t, i) for PP, t, i in sub if PP == P]
        by_P[P] = math.sqrt(sum((_model_i(p, P, t) - i) ** 2 for t, i in pts) / len(pts))
    return {'N': N, 'abs': abs_, 'rel_rms': rel, 'rel_mean': abs_ / mean_i * 100, 'by_P': by_P,
            'pass_abs': abs_ <= 0.05, 'pass_rel': rel <= 5.0}


def fit_report(data, p, prec, title=''):
    A1, C, b, n = p
    L = [f'# 暴雨强度公式拟合与精度检验{("：" + title) if title else ""}', '',
         f'拟合结果（年最大值法或年多个样法以输入的雨强表为准）：', '',
         f'    i = {A1:.4f}(1+{C:.4f}·lgP)/(t+{b:.3f})^{n:.4f}   （mm/min）',
         f'    q = {A1 * K167:.3f}(1+{C:.4f}·lgP)/(t+{b:.3f})^{n:.4f}   （L/(s·hm²)）', '',
         '方法：先按导则 5.1.1 的“数值逼近法”扫 b 求初值，再用带阻尼的高斯—牛顿法（附录 B.0.4）对 A1、C、b、n '
         '一起求解，目标是绝对误差平方和最小。', '']
    if prec:
        L += [f'## 精度检验（附录 B.0.5，重现期 2～20 年，{prec["N"]} 个点）', '',
              f'- 平均绝对均方差：**{prec["abs"]:.4f} mm/min**（一般强度地区不宜大于 0.05）→ {"满足" if prec["pass_abs"] else "不满足"}',
              f'- 平均相对均方差：**{prec["rel_rms"]:.2f}%**（逐点相对误差的均方根；强度较大地区不宜大于 5%）→ {"满足" if prec["pass_rel"] else "不满足"}',
              f'- 另一种常见算法（绝对均方差 ÷ 平均雨强）：{prec["rel_mean"]:.2f}%。各地报告两种算法都有人用，报告里要写明。', '',
              '| 重现期 | 绝对均方差 mm/min |', '|---|---|']
        L += [f'| {P:g} | {v:.4f} |' for P, v in prec['by_P'].items()]
    else:
        L.append('雨强表里没有 2～20 年的数据，无法按 B.0.5 检验。')
    L += ['', '## 逐点对照', '', '| P | t | 表中 i | 公式 i | 差 |', '|---|---|---|---|---|']
    for P, t, i in data:
        fi = _model_i(p, P, t)
        L.append(f'| {P:g} | {t:g} | {i:.4f} | {fi:.4f} | {fi - i:+.4f} |')
    L += ['', '---', f'storm-formula-diff {__version__} 生成。拟合只能复核已有的 P-i-t 表，频率分析（选样、适线）'
          '要用原始雨量资料另做。']
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- chicago
def chicago(fm, T, duration, r, step=5.0, sub=0.05):
    """芝加哥法雨型（导则附录 D 式 1、2）：返回 [(起, 止, 时段平均雨强 mm/min, 时段雨量 mm)]。

    用该重现期下的 i = A/(t+b)^n（总公式时 A = A1(1+C·lgP)），峰前 i(tb) = A[(1-n)tb/r + b]/(tb/r + b)^(n+1)，
    峰后把 r 换成 1-r。时段雨量用细分步长数值积分。"""
    if not 0 < r < 1:
        raise ValueError('雨峰位置系数 r 必须在 0～1 之间')
    if fm.kind != 'total':
        raise ValueError('芝加哥雨型目前只支持总公式')
    P = fm.p_in(T)
    A = fm.A * (1 + fm.C * math.log10(P)) / K167
    b, n = fm.b, fm.n
    tp = r * duration

    def inst(x):
        if x <= tp:
            tb = tp - x
            u = tb / r
        else:
            ta = x - tp
            u = ta / (1 - r)
        return A * ((1 - n) * u + b) / (u + b) ** (n + 1)

    out, s = [], 0.0
    while s < duration - 1e-9:
        e = min(duration, s + step)
        k = max(1, int(round((e - s) / sub)))
        h = (e - s) / k
        depth = sum(inst(s + (j + 0.5) * h) for j in range(k)) * h
        out.append((s, e, depth / (e - s), depth))
        s = e
    return out, A * duration / (duration + b) ** n


# ---------------------------------------------------------------- 模板
TEMPLATE_PIPES = ['管段编号', '下游管段', '所在道路', '本段汇水面积hm2', '径流系数', '地面集水时间min', '长度m',
                  '管径mm', '渠宽mm', '渠高mm', '坡度‰', '粗糙系数', '设防重现期']


def write_csv(path, header, rows):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='storm_formula_diff', description=__doc__.split('\n')[0])
    ap.add_argument('--version', action='version', version=__version__)
    sp = ap.add_subparsers(dest='cmd', required=True)

    a = sp.add_parser('compare', help='新旧公式对比')
    a.add_argument('--old', required=True, help='旧公式：JSON 文件或一行公式文字')
    a.add_argument('--new', required=True, help='新公式：JSON 文件或一行公式文字')
    a.add_argument('--t', default=','.join(map(str, DEF_T)), help='历时列表（min），逗号分隔')
    a.add_argument('--p', default=','.join(map(str, DEF_P)), help='设计重现期列表（年），逗号分隔')
    a.add_argument('--out', default='out'); a.add_argument('--title', default='')

    b = sp.add_parser('recheck', help='既有雨水管渠按新旧公式复核')
    b.add_argument('pipes', help='管段表 CSV（--template 生成）')
    b.add_argument('--new', required=True); b.add_argument('--old')
    b.add_argument('--t1', type=float, default=10.0, help='没填地面集水时间时用的 t1（min，4.1.11 宜 5～15）')
    b.add_argument('--standard', type=float, default=3.0, help='没填设防重现期时用的值（年）')
    b.add_argument('--out', default='out'); b.add_argument('--title', default='')

    c = sp.add_parser('fit', help='从 P-i-t 表拟合总公式并做精度检验')
    c.add_argument('table', help='CSV：首行“重现期,5,10,…”，以下每行一个重现期')
    c.add_argument('--unit', choices=['i', 'q'], default='i', help='表中数值单位：i（mm/min）或 q（L/(s·hm²)）')
    c.add_argument('--convert', choices=['none', 'e2m'], default='none',
                   help='e2m：表中重现期是“修正前”的设计重现期（如海口简本表 2），先换算再拟合')
    c.add_argument('--out', default='out'); c.add_argument('--title', default='')

    d = sp.add_parser('chicago', help='芝加哥法设计雨型')
    d.add_argument('--formula', required=True); d.add_argument('--p', type=float, required=True, help='设计重现期（年）')
    d.add_argument('--duration', type=float, default=120); d.add_argument('--r', type=float, default=0.4, help='综合雨峰位置系数')
    d.add_argument('--step', type=float, default=5); d.add_argument('--out', default='out')

    e = sp.add_parser('template', help='生成管段表空白模板')
    e.add_argument('prefix')

    args = ap.parse_args(argv)
    try:
        if args.cmd == 'template':
            write_csv(args.prefix + '_管段.csv', TEMPLATE_PIPES,
                      [['Y1', 'Y2', '示例路', '1.2', '0.6', '10', '40', '600', '', '', '3', '0.013', '3']])
            print(f'已生成 {args.prefix}_管段.csv')
            return 0
        os.makedirs(args.out, exist_ok=True)
        if args.cmd == 'compare':
            old, new = load_formula(args.old, '旧公式'), load_formula(args.new, '新公式')
            ts = [float(x) for x in args.t.split(',')]; ps = [float(x) for x in args.p.split(',')]
            rows = compare(old, new, ts, ps)
            with open(os.path.join(args.out, 'compare.md'), 'w', encoding='utf-8') as f:
                f.write(compare_report(old, new, rows, args.title))
            write_csv(os.path.join(args.out, 'compare.csv'),
                      ['历时min', '重现期', 'q旧', 'q新', 'i旧', 'i新', '雨量旧mm', '雨量新mm', '增减%', '旧雨强在新公式下的重现期'],
                      [[r['t'], r['T'], f'{r["q_old"]:.3f}', f'{r["q_new"]:.3f}', f'{r["i_old"]:.4f}', f'{r["i_new"]:.4f}',
                        f'{r["H_old"]:.2f}', f'{r["H_new"]:.2f}', f'{r["change_pct"]:.2f}', fmt_T(r['T_eq_new'], r['T_eq_flag'])]
                       for r in rows])
            ch = [r['change_pct'] for r in rows if r['T'] <= 20]
            print(f'2～20 年新公式比旧公式 {min(ch):+.1f}%～{max(ch):+.1f}% → {args.out}/compare.md')
            return 0
        if args.cmd == 'recheck':
            new = load_formula(args.new, '新公式')
            old = load_formula(args.old, '旧公式') if args.old else None
            pipes, order = load_pipes(args.pipes)
            res = recheck(pipes, order, old, new, args.t1, args.standard)
            with open(os.path.join(args.out, 'recheck.md'), 'w', encoding='utf-8') as f:
                f.write(recheck_report(res, old, new, args.title, args.standard))
            write_csv(os.path.join(args.out, 'recheck.csv'),
                      ['管段编号', '断面', '累计面积hm2', '综合径流系数', '降雨历时min', '满流流速', '满流流量Ls', '设防重现期',
                       '旧公式能抵御', '新公式能抵御', '新公式达标'],
                      [[r['id'], r['size'], f'{r["F_cum"]:.3f}', f'{r["psi_cum"]:.3f}', f'{r["t"]:.2f}', f'{r["v"]:.3f}',
                        f'{r["Qcap"]:.1f}', r['std'], fmt_T(r['T_old'], r['T_old_flag']) if old else '',
                        fmt_T(r['T_new'], r['T_new_flag']), '是' if r['ok_new'] else '否'] for r in res])
            bad = [r for r in res if not r['ok_new']]
            print(f'{len(res)} 段，按新公式不达标 {len(bad)} 段 → {args.out}/recheck.md')
            return 1 if bad else 0
        if args.cmd == 'fit':
            data = load_itp(args.table, args.unit, args.convert)
            p = fit_total(data)
            prec = precision(data, p, *((e2m(2), e2m(20)) if args.convert == "e2m" else (2, 20)))
            with open(os.path.join(args.out, 'fit.md'), 'w', encoding='utf-8') as f:
                f.write(fit_report(data, p, prec, args.title))
            with open(os.path.join(args.out, 'fit.json'), 'w', encoding='utf-8') as f:
                json.dump({'name': args.title or '拟合公式', 'kind': 'total', 'unit': 'i', 'A': p[0], 'C': p[1], 'b': p[2],
                           'n': p[3], 'precision': prec and {k: v for k, v in prec.items() if k != 'by_P'}},
                          f, ensure_ascii=False, indent=1)
            msg = f'i={p[0]:.4f}(1+{p[1]:.4f}lgP)/(t+{p[2]:.3f})^{p[3]:.4f}'
            if prec:
                msg += f'；2～20 年绝对均方差 {prec["abs"]:.4f} mm/min，相对 {prec["rel_rms"]:.2f}%'
            print(msg + f' → {args.out}/fit.md')
            return 0
        if args.cmd == 'chicago':
            fm = load_formula(args.formula, '公式')
            rows, total = chicago(fm, args.p, args.duration, args.r, args.step)
            write_csv(os.path.join(args.out, 'chicago.csv'), ['起min', '止min', '平均雨强mm/min', '时段雨量mm'],
                      [[f'{s:g}', f'{e:g}', f'{i:.4f}', f'{h:.3f}'] for s, e, i, h in rows])
            print(f'P={args.p:g} 年、{args.duration:g} min、r={args.r:g}：总雨量 {sum(r[3] for r in rows):.2f} mm'
                  f'（公式直接算 {total:.2f} mm）→ {args.out}/chicago.csv')
            return 0
    except ValueError as e:
        print('输入有误：' + str(e), file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
