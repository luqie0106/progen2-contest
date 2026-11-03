"""User-authorized complete request shapes only; no GPU imports."""
REQUESTS=frozenset(((8,32,256),(4,32,512)))


def enabled(batch,capacity,generated):
    return (batch,capacity-generated,generated) in REQUESTS
