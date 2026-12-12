"""Shared constants for the ProbeCast MANET experiments."""
import numpy as np

# network and mobility
N_NODES = 60
AREA = 1000.0            # square side, m
T_SLOTS = 1200           # 1 s slots -> 20 min per run
WIN = 10                 # slots per evidence window
SPEED = (1.0, 10.0)      # random waypoint speed range, m/s
PAUSE = (0.0, 10.0)

# channel (log-distance path loss with static + fast shadowing)
P_TX = 20.0              # dBm, nominal transmit power
PL0 = 40.0               # dB at d0 = 1 m
N_PL = 2.8               # path-loss exponent
SIGMA_STATIC = 2.0       # dB, per-link static shadowing
SIGMA_FAST = 3.0         # dB, per-packet fading
SENS = -88.0             # dBm receiver sensitivity
SIGMA_LINK = np.sqrt(SIGMA_STATIC ** 2 + SIGMA_FAST ** 2)
Q_NEIGH = 0.15           # neighbour threshold on mean reception probability
GPS_STD = 5.0            # m, position error in honest Hello claims
HELLO_EVERY = 2

# traffic
N_FLOWS = 10
PKT_PER_SLOT = 4
PKT_BYTES = 512
FLOW_REASSIGN = 300
FLOOD_RATE = 0.5          # route-discovery floods per slot
MAX_HOPS = 15
ARQ = 3                   # MAC attempts for unicast
HONEST_DROP = 0.03        # queue overflow / congestion losses of honest relays

# energy, first-order radio model
E_ELEC = 50e-9            # J/bit
EPS_FS = 10e-12           # J/bit/m^2
HELLO_BYTES = 48
CTRL_BYTES = 64
DIGEST_HDR = 8
DIGEST_ENTRY = 6

# evidence
GRID = np.linspace(0.0, 1.0, 21)   # drop-probability grid
FORGET = 0.97                      # log-likelihood decay per window
HIST = 12                          # windows seen by the temporal detector

ATTACKS = ["blackhole", "grayhole", "onoff", "mimicry", "spoof", "coalition"]
PRIOR_B = 3.0                      # log-prior b*log(1-delta)
DELTA0 = 0.2                       # misbehaviour threshold on drop probability
W_SECOND = 0.1                     # weight of second-hand evidence in baseline fusion
