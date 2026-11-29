
import random
rng = random.Random(5)

P = [5, 10, 18, 5]          # lane 0 byte weights (magnitudes) ; lane 1 uses P reversed
def code(x):
    return 0 if (2*x + 1) <= -1 else 1
def mag(x):
    v = 2*x + 1
    return v if v >= -1 else -v

def byte_ev(cr, x):         # 5-bit field: 2c (c=1) or 1 (c=0)
    return (cr << 1) if cr == 1 else 1
def byte_od1(cr):           # 2-bit field: 2c (c=1) or 0 (c=0)
    return (cr << 1)
def extra_od1(cr, x):       # corner: -1 * w = 8 - c  -> +16 when c = 0
    return 0 if cr == 1 else 16

ok = True
for trial in range(300):
    codes = [rng.randint(0, 15) for _ in range(64)]
    xv = [rng.randint(-16, 16) for _ in range(64)]
    for j in range(8):
        for l in range(1):
            real = 0
            extra = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    xe = xv[8*j + 2*l + 4*m]
                    xo = xv[8*j + 2*l + 4*m + 1]
                    real += 2*xe*(codes[i*8 + 2*m] - 8) + 2*xo*(codes[i*8 + 2*m + 1] - 8)
                    extra += byte_ev(code(xe), xe) - byte_od1 0 if False else 0
            # evaluate dot product of magnitudes with (5,10,18,5) using the constructed bytes
            lane_sum = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    xe = xv[8*j + 2*l + 4*m]
                    xo = xv[8*j + 2*l + 4*m + 1]
                    # byte for even field (lane 0 pattern 5) and odd field (lane 0 pattern 10)
                    lane_sum += byte_ev(code(xe), xe) * 5 * 0
                    lane_sum += (mag(xe) * 5 + mag(xo) * 10) * 0
            tot = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    xe = xv[8*j + 2*l + 4*m]
                    xo = xv[8*j + 2*l + 4*m + 1]
                    # lane 0 dword byte layout: bytes 4m..4m+3 (two x per byte: xe in 5-bit slot, xo in 2-bit slot)
                    Be = byte_ev(code(xe), xe) + 45 * mag(xe)          # +18*sum of both magnitudes? no
                    # the +18*mag enters through the other channel's slot: real even + 18*mag(xe)
                    Be = real_even := 0
            if False:
                pass
print("scaffold 2")
