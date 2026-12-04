import csv
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import storm_formula_diff as s  # noqa: E402

EX = os.path.join(ROOT, 'examples')
TS = [5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 240]
PS = [2, 3, 5, 10, 20, 30, 50, 100]
# 海口暴雨强度公式（修订版）简版报告表 2，总公式 Ia 的 q 值（Ib 的值在 examples/haikou_table2_q.csv）
IA = {5: [411.81, 438.39, 474.62, 526.84, 581.02, 613.21, 654.07, 709.83],
      60: [191.28, 203.63, 220.46, 244.71, 269.88, 284.83, 303.81, 329.71],
      240: [91.17, 97.05, 105.07, 116.63, 128.62, 135.75, 144.80, 157.14]}
HEAD = '管段编号,下游管段,本段汇水面积hm2,径流系数,地面集水时间min,长度m,管径mm,渠宽mm,渠高mm,坡度‰,粗糙系数,设防重现期\n'


def haikou_new():
    return s.load_formula(os.path.join(EX, 'haikou_new_Ib.json'))


def haikou_old():
    return s.load_formula(os.path.join(EX, 'haikou_old_Ia.json'))


def plain():
    return s.Formula(A=2000, C=0.7, b=10, n=0.7)


class TestFormula(unittest.TestCase):
    def test_reproduce_haikou_table2_new(self):
        f = haikou_new()
        with open(os.path.join(EX, 'haikou_table2_q.csv'), encoding='utf-8-sig') as fh:
            rows = list(csv.reader(fh))
        ts = [float(x) for x in rows[0][1:]]
        n = 0
        for r in rows[1:]:
            T = float(r[0])
            for t, v in zip(ts, r[1:]):
                self.assertAlmostEqual(f.q(t, T), float(v), delta=0.006, msg=f't={t} T={T}')
                n += 1
        self.assertEqual(n, 88)

    def test_reproduce_haikou_table2_old(self):
        f = haikou_old()
        for t, vals in IA.items():
            for T, v in zip(PS, vals):
                self.assertAlmostEqual(f.q(t, T), v, delta=0.1, msg=f't={t} T={T}')

    def test_without_correction_differs(self):
        f = haikou_new()
        f.convert = 'none'
        self.assertLess(f.q(5, 2), 415)  # 不做重现期修正就复现不出表 2 的 426.97

    def test_e2m_m2e(self):
        for T in (0.5, 1, 2, 3, 5, 10, 50):
            self.assertAlmostEqual(s.m2e(s.e2m(T)), T, places=9)
        self.assertAlmostEqual(s.e2m(2), 2.5415, places=4)
        with self.assertRaises(ValueError):
            s.m2e(1)

    def test_parse_variants(self):
        a = s.parse_formula_text('q=167*14.2(1+0.6lgP)/(t+8)^0.65')
        b = s.parse_formula_text('i=14.2(1+0.6lgP)/(t+8)^0.65')
        c = s.parse_formula_text('q = 2371.4 × (1+0.6lgP) / (t+8)^0.65')
        self.assertAlmostEqual(a.q(20, 3), b.q(20, 3), places=9)
        self.assertAlmostEqual(a.q(20, 3), c.q(20, 3), places=9)
        d = s.parse_formula_text('q=2795.883(1+0.490lgP)/(t+19.757)^0.642;e2m')
        self.assertEqual(d.convert, 'e2m')
        with self.assertRaises(ValueError):
            s.parse_formula_text('q=abc')

    def test_solve_inverse_total(self):
        for conv in ('none', 'e2m'):
            f = s.Formula(A=2000, C=0.7, b=10, n=0.7, convert=conv)
            for t in (5, 30, 120):
                for T in (1.5, 3, 10, 50):
                    v, flag = f.solve_T(t, f.q(t, T))
                    self.assertEqual(flag, '')
                    self.assertAlmostEqual(v, T, places=6)

    def test_single_formula_interp_and_inverse(self):
        rows = [(2, 1800, 8, 0.70), (5, 2200, 9, 0.70), (10, 2500, 10, 0.70)]
        f = s.Formula(kind='single', rows=rows)
        self.assertAlmostEqual(f.q(20, 5), 2200 / 29 ** 0.7, places=9)
        q3 = f.q(20, 3)
        self.assertTrue(f.q(20, 2) < q3 < f.q(20, 5))
        v, flag = f.solve_T(20, q3)
        self.assertAlmostEqual(v, 3, places=5)

    def test_compare_equivalent_period(self):
        rows = s.compare(haikou_old(), haikou_new(), [30], [3])
        r = rows[0]
        self.assertAlmostEqual(haikou_new().q(30, r['T_eq_new']), r['q_old'], places=6)
        self.assertTrue(2.0 < r['T_eq_new'] < 2.3)
        self.assertTrue(0 < r['change_pct'] < 6)


class TestFit(unittest.TestCase):
    def test_recover_synthetic(self):
        true = (12.0, 0.75, 9.5, 0.68)
        data = [(P, t, s._model_i(true, P, t)) for P in PS for t in TS]
        p = s.fit_total(data)
        for a, b in zip(p, true):
            self.assertAlmostEqual(a, b, delta=abs(b) * 1e-3)
        prec = s.precision(data, p)
        self.assertLess(prec['abs'], 1e-4)
        self.assertTrue(prec['pass_abs'] and prec['pass_rel'])

    def test_recover_haikou_from_table(self):
        data = s.load_itp(os.path.join(EX, 'haikou_table2_q.csv'), 'q', 'e2m')
        A1, C, b, n = s.fit_total(data)
        self.assertAlmostEqual(A1 * 167, 2795.883, delta=1.0)
        self.assertAlmostEqual(C, 0.490, delta=0.001)
        self.assertAlmostEqual(b, 19.757, delta=0.01)
        self.assertAlmostEqual(n, 0.642, delta=0.001)

    def test_precision_fails_when_off(self):
        true = (12.0, 0.75, 9.5, 0.68)
        data = [(P, t, s._model_i(true, P, t) * 1.12) for P in PS for t in TS]
        prec = s.precision(data, true)
        self.assertFalse(prec['pass_rel'])
        self.assertAlmostEqual(prec['rel_rms'], 100 * (1 - 1 / 1.12), places=6)
        self.assertEqual(sorted(prec['by_P']), [2, 3, 5, 10, 20])


class TestChicago(unittest.TestCase):
    def test_total_depth_and_peak(self):
        rows, total = s.chicago(haikou_new(), 3, 120, 0.4, 5)
        self.assertAlmostEqual(sum(r[3] for r in rows), total, delta=total * 1e-4)
        peak = max(rows, key=lambda r: r[2])
        self.assertTrue(peak[0] <= 48 <= peak[1])
        self.assertEqual(len(rows), 24)

    def test_bad_r(self):
        with self.assertRaises(ValueError):
            s.chicago(haikou_new(), 3, 120, 1.2)


class TestRecheck(unittest.TestCase):
    def write(self, text):
        p = os.path.join(tempfile.mkdtemp(), 'pipes.csv')
        with open(p, 'w', encoding='utf-8-sig') as f:
            f.write(text)
        return p

    def test_single_pipe_hand_calc(self):
        p = self.write(HEAD + 'A,,2.0,0.6,10,100,800,,,2,0.013,3\n')
        f = plain()
        res = s.recheck(*s.load_pipes(p), None, f)[0]
        D, S = 0.8, 0.002
        v = 1 / 0.013 * (D / 4) ** (2 / 3) * math.sqrt(S)
        Q = v * math.pi * D * D / 4 * 1000
        self.assertAlmostEqual(res['v'], v, places=9)
        self.assertAlmostEqual(res['Qcap'], Q, places=6)
        self.assertAlmostEqual(res['t'], 10)
        self.assertAlmostEqual(f.q(10, res['T_new']) * 1.2, Q, places=4)
        self.assertAlmostEqual(res['Q_new'], f.q(10, 3) * 1.2, places=6)

    def test_time_accumulates_along_longest_path(self):
        p = self.write(HEAD + 'A,C,1,0.6,10,300,600,,,3,0.013,\nB,C,1,0.6,15,50,600,,,3,0.013,\n'
                              'C,,1,0.8,,60,1000,,,2,0.013,\n')
        res = {r['id']: r for r in s.recheck(*s.load_pipes(p), None, plain())}
        tA = 10 + res['A']['t2']
        tB = 15 + res['B']['t2']
        self.assertAlmostEqual(res['C']['t'], max(tA, tB), places=9)
        self.assertAlmostEqual(res['C']['F_cum'], 3)
        self.assertAlmostEqual(res['C']['psi_cum'], (0.6 + 0.6 + 0.8) / 3, places=9)
        self.assertEqual(res['A']['std'], 3.0)

    def test_box_culvert(self):
        v, Q = s.full_flow('box', 0, 2.0, 1.0, 0.001, 0.014)
        R = 2.0 / 6
        self.assertAlmostEqual(v, 1 / 0.014 * R ** (2 / 3) * math.sqrt(0.001), places=9)
        self.assertAlmostEqual(Q, v * 2.0 * 1000, places=6)

    def test_errors(self):
        with self.assertRaises(ValueError):
            s.load_pipes(self.write(HEAD + 'A,X,1,0.6,10,100,600,,,3,,\n'))
        with self.assertRaises(ValueError):
            s.recheck(*s.load_pipes(self.write(HEAD + 'A,B,1,0.6,10,100,600,,,3,,\nB,A,1,0.6,10,100,600,,,3,,\n')),
                      None, plain())
        with self.assertRaises(ValueError):
            s.load_pipes(self.write(HEAD + 'A,,1,1.3,10,100,600,,,3,,\n'))

    def test_demo_cli(self):
        out = tempfile.mkdtemp()
        rc = s.main(['recheck', os.path.join(EX, 'demo_pipes.csv'), '--old', os.path.join(EX, 'haikou_old_Ia.json'),
                     '--new', os.path.join(EX, 'haikou_new_Ib.json'), '--out', out])
        self.assertEqual(rc, 1)
        with open(os.path.join(out, 'recheck.md'), encoding='utf-8') as fh:
            self.assertIn('新增不达标', fh.read())
        self.assertEqual(s.main(['compare', '--old', 'q=2000(1+0.7lgP)/(t+10)^0.7',
                                 '--new', 'q=2100(1+0.7lgP)/(t+10)^0.7', '--out', out]), 0)
        self.assertEqual(s.main(['recheck', os.path.join(out, 'nope.csv'), '--new', 'q=bad', '--out', out]), 2)


if __name__ == '__main__':
    unittest.main()
