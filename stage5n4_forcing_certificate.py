#!/usr/bin/env python3
"""Stage 5N Lemma 5N.4: deterministic forcing-event certificate.

This is NOT a Monte Carlo simulation and does not sample particular histories.
It verifies the sufficient five-interval inequalities for every allowed
starting position (in the closed unit disk), heading in the prescribed
windows, and five interval lengths >= tau_star.

A, B1, B2, C, D are successive intervals; refresh at the START:
 A: k -> x ~ 0, |y| near 1
 B1: j -> x near +1, |y| near 0
 B2: l -> x near -1, |y| near 0
 C: j -> x near -1, |y| near 0
 D: l -> x near +1, |y| near 0

The proof uses exact exponential relaxation. Let
  a = exp(-tau_star), s = sin(eta), c = cos(eta).
Sufficient strict margins are
  X = c - s - 4*a > 0,
  Y = c*(1-a) - (s + 2*a) > 0.
Then exactly one k-crossing occurs in C and exactly one in D,
these are consecutive k-events, and their signed y-separations
have the same sign as the A-heading transverse sign.

The positive-probability event is
 P(E) = 3**(-5) * (2*eta/pi) * (eta/pi)**4 * exp(-15*r*tau_star)
for the Part I model. This is strictly positive for every FINITE r>0.

The rational certificate below uses the elementary inequalities
 sin(1/10) < 1/10,
 cos(1/10) > 199/200,  (cos x > 1 - x*x/2 for x != 0),
 exp(-5) < 1/100.     (exp(5) > 100 by its Taylor series.)
Hence no numerical floating-point calculation is needed to prove the margins.

Optional mpmath.iv calculations tighten the reported margins, with
outward-rounded intervals, and print P(E) on the supplied r grid.
This script verifies the GEOMETRIC forcing argument, not the full
Palm identity, conditional association theorem or Green--Kubo step.
"""

from fractions import Fraction

ETA = Fraction(1, 10)
TAU_STAR = 5
S_UPPER = Fraction(1, 10)
C_LOWER = Fraction(199, 200)
A_UPPER = Fraction(1, 100)


def rational_certificate():
    """Prove strict positivity via conservative rational inequalities."""
    x_margin_lower = C_LOWER - S_UPPER - 4 * A_UPPER
    y_margin_lower = C_LOWER * (1 - A_UPPER) - (S_UPPER + 2 * A_UPPER)
    assert x_margin_lower > 0, 'No certified longitudinal margin'
    assert y_margin_lower > 0, 'No certified transverse margin'
    return x_margin_lower, y_margin_lower


def optional_interval_report():
    """Tighter enclosures, if mpmath is installed (not needed for proof)."""
    try:
        import mpmath as mp
    except ImportError:
        print('mpmath unavailable; exact rational certificate is sufficient.')
        return

    mp.iv.dps = 60
    eta, tau = mp.iv.mpf('0.1'), mp.iv.mpf('5')
    s, c, a = mp.iv.sin(eta), mp.iv.cos(eta), mp.iv.exp(-tau)
    longitudinal = c - s - 4*a
    transverse = c*(1-a) - (s+2*a)
    assert longitudinal.a > 0 and transverse.a > 0
    print('Tighter interval enclosures (outward-rounded):')
    print(f'  x separation margin: {longitudinal}')
    print(f'  y token margin:       {transverse}')

    print('\nStrict positivity of P(E) and approximate probability magnitudes:')
    r_grid = ['0.02', '0.25', '0.5', '1', '2', '4', '8', '16', '64']
    for r_txt in r_grid:
        r = mp.iv.mpf(r_txt)
        prob = ((mp.iv.mpf(1)/3)**5 * (2*eta/mp.iv.pi)
                * (eta/mp.iv.pi)**4 * mp.iv.exp(-15*r*tau))
        assert prob.a > 0
        print(f'  r={r_txt:>5}: P(E)>0 certified; magnitude ~{mp.nstr(mp.mpf(prob.a), 8)}')
    print('\nNote: extremely small probability is still positive, not evidence of')
    print('frequent occurrence at large r.')


def main():
    print('=' * 69)
    print('STAGE 5N.4 — FIVE-INTERVAL FORCING CERTIFICATE')
    print('=' * 69)
    x, y = rational_certificate()
    print('Exact rational, model-wide sufficient margins:')
    print(f'  longitudinal X > {x} = {float(x):.5f} > 0')
    print(f'  transverse   Y > {y} = {float(y):.5f} > 0')
    print('\nGEOMETRIC CERTIFICATE: PASS')
    print('  C: exactly one crossing involving k, with partner j.')
    print('  D: exactly one crossing involving k, with partner l.')
    print('  These k-crossings are consecutive.')
    print('  Both tokens equal the A-draw transverse sign, on event E.')
    print('  The conclusion holds for all permitted initial positions,')
    print('  headings and durations >= 5, not just sampled trajectories.')
    print('\nThe event E has P(E)>0 for every finite r>0.')
    print('Scope: does not certify Stage 5N Level 1, Palm normalization or')
    print('the full theorem independently.')
    print()
    optional_interval_report()


if __name__ == '__main__':
    main()
