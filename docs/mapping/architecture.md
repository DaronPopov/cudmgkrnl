# Mapping architecture

The mapping headers are independently includable and are not included by `runtime.hpp`. The
production `Runtime`, its buffer registry, bounded submission records, sequential epochs, and
AddFloat persistent ring are unchanged.

`src/mapping/experimental_dispatch.hpp` defines a fixed-layout command (at most 64 bytes) with a
small operation ID, logical geometry, and scalar/pointer union. `experimental_dispatch.cu` contains
the explicitly linked operation cases. The command contains no owning C++ objects, but does contain
raw device addresses. It is an internal experiment, not an authorization-bearing Runtime command.
The caller is responsible for pointer validity, allocation lifetime, bounds, and stream ordering.

The public `launch_ordinary` and `launch_persistent` entry points in the internal module take a
caller-selected CUDA stream. They do not create a stream, allocation pool, handle registry, or
completion authority. Callers must observe completion themselves. There is no host/device command
ring in this experiment.

The two operation bodies (SAXPY and clamped affine transform) are called from either launch path.
Ordinary execution uses a conventional grid and derives each logical index from CUDA block/thread
coordinates. The one-CTA path stripes logical indexes by physical `threadIdx.x` and CTA width. Thus
logical block size is metadata for the context; it need not match either physical kernel geometry.
Every in-range element receives one loop iteration. Payload dispatch is fixed to the two listed
operations and unknown IDs are rejected before launch.

The persistent-shaped launch is an experimental single CTA that completes one command and exits. It
does **not** run through Runtime's already-resident worker or its production ring. Safe integration
requires Runtime admission, checked `BufferHandle` resolution, pinning, command publication, ticket
completion, and conservative recovery to be designed together; none is claimed here.
