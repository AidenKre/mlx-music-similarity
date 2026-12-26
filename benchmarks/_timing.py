"""How one measurement of the benchmark is taken.

A measurement is one pass of one system over all it is given. It is taken with three
readers: the wall clock, the CPU time of the benchmark with its child processes, and the
busy CPU time of the whole machine. The last one shows what the rest of the machine was
doing during the pass, which slows the systems that compute on the CPU far more than those
that compute on the GPU. The readers are passed in, so the timing can be tested without a
clock.

Nothing here knows what a system is or what it is given: a pass is a function that is
called. Only the standard library is used.
"""

import ctypes
import resource
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

# What reads a clock or a counter: it gives seconds, and only the difference between two
# readings means anything.
type Reader = Callable[[], float]

# The kernel counts the CPU time of the machine in ticks, this many to a second.
_TICKS_PER_SECOND = 100

# What `host_processor_info` is asked for to get those ticks, and how many numbers it gives
# for each core: the ticks spent in user code, in the system, idle, and in user code at low
# priority.
_PROCESSOR_CPU_LOAD_INFO = 2
_CPU_STATES = 4


@dataclass(frozen=True)
class Sample:
    """What one timed pass of one system took.

    Attributes:
        wall_seconds: The time that went by, on the wall clock.
        cpu_seconds: The CPU time the benchmark used, its child processes included. It is
            more than the wall time when several cores were at work.
        rest_cpu_seconds: The CPU time everything else on the machine used meanwhile.
    """

    wall_seconds: float
    cpu_seconds: float
    rest_cpu_seconds: float


def own_cpu_seconds(
    usage: Callable[[int], resource.struct_rusage] = resource.getrusage,
) -> float:
    """Give the CPU time this process and its child processes have used so far, in seconds.

    It is the time in user code and in the system, of the process itself and of the
    children it has waited for. The kernel is asked for the resources each of the two has
    used, which it counts in microseconds. `os.times` gives the same four times in
    hundredths of a second.

    Args:
        usage: Gives the resources used by the process itself or by its children, as it is
            asked for the one or the other.
    """
    own, children = usage(resource.RUSAGE_SELF), usage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def busy_seconds(ticks: Sequence[int]) -> float:
    """Turn the kernel's four counts of CPU ticks into the seconds the machine was busy.

    The counts are for user code, the system, idle, and user code at low priority, in that
    order and summed over all the cores. All but the idle ones count as busy.
    """
    user, system, _idle, nice = ticks
    return (user + system + nice) / _TICKS_PER_SECOND


def summed_over_cores(counts: Sequence[int]) -> list[int]:
    """Add up the kernel's counts of CPU ticks over the cores, each kind of tick by itself.

    The kernel gives four counts for every core, one core after the other: the ticks in user
    code, in the system, idle, and in user code at low priority. What comes back is those
    four for all the cores together, in the same order, which is what `busy_seconds` takes.
    """
    return [sum(counts[state::_CPU_STATES]) for state in range(_CPU_STATES)]


def kernel_counts() -> list[int]:
    """Ask the kernel for its counts of CPU ticks since the machine started, core by core.

    It is the kernel of macOS that is asked, so this works nowhere else. There are four
    counts for every core, in the order `summed_over_cores` takes them.

    The counts are asked for core by core, with `host_processor_info`. The kernel also has
    them summed over the cores, through `host_statistics`, but it answers that call afresh
    only a few times a second and otherwise repeats its last answer. Two readings a fraction
    of a second apart would then show no time at all, or the time of a whole second.

    Raises:
        OSError: If the kernel does not answer.
    """
    library, host, task = _kernel()
    cores = ctypes.c_uint()
    ticks = ctypes.POINTER(ctypes.c_uint)()
    count = ctypes.c_uint()
    status = library.host_processor_info(
        host,
        _PROCESSOR_CPU_LOAD_INFO,
        ctypes.byref(cores),
        ctypes.byref(ticks),
        ctypes.byref(count),
    )
    if status != 0:
        raise OSError(f"host_processor_info failed with status {status}")
    counts = ticks[: count.value]
    # The kernel put the counts in memory it gave to this process, which is given back.
    library.vm_deallocate(
        task, ctypes.cast(ticks, ctypes.c_void_p), count.value * ctypes.sizeof(ctypes.c_uint)
    )
    return counts


def machine_cpu_seconds(counts: Callable[[], Sequence[int]] = kernel_counts) -> float:
    """Give the CPU time all the cores of the machine have been busy since it started.

    The kernel counts it in hundredths of a second for each core. Unless it is given
    other counts, those of the kernel of macOS are asked for, so this works nowhere else.

    Args:
        counts: Gives the kernel's counts of CPU ticks: four for every core, one core after
            the other.

    Raises:
        OSError: If the kernel is asked and does not answer.
    """
    return busy_seconds(summed_over_cores(counts()))


def take_sample(
    timed: Callable[[], object],
    *,
    wall: Reader = time.perf_counter,
    own_cpu: Reader = own_cpu_seconds,
    machine_cpu: Reader = machine_cpu_seconds,
) -> Sample:
    """Run something once, and give what it took by the three readers.

    Each reader is read once before the run and once after it. The wall clock is read last
    before and first after, so the time it shows holds nothing of the other two readings.

    The CPU time of the rest of the machine is what the machine was busy less what the
    benchmark used. The machine counts more coarsely than the process, so the difference
    can come out a little below zero, and is then given as zero.

    Args:
        timed: What is run. Nothing is done with what it returns.
        wall: Reads the wall clock.
        own_cpu: Reads the CPU time of the benchmark and its child processes.
        machine_cpu: Reads the busy CPU time of the whole machine.
    """
    machine_before = machine_cpu()
    own_before = own_cpu()
    start = wall()
    timed()
    wall_seconds = wall() - start
    own = own_cpu() - own_before
    machine = machine_cpu() - machine_before
    return Sample(wall_seconds, own, max(0.0, machine - own))


def measure[B](
    embed: Callable[[B], object],
    batches: Sequence[B],
    *,
    wall: Reader = time.perf_counter,
    own_cpu: Reader = own_cpu_seconds,
    machine_cpu: Reader = machine_cpu_seconds,
) -> Sample:
    """Take the sample of one pass of a system over the batches.

    The system is first given the first batch with no reader running. A system that
    computes on the GPU is slow on its first call after another system has kept the CPU
    busy, and that call would count against it or not by its place in the round. Then the
    system is given every batch in order, one call each, and those calls are what is timed.
    """
    embed(batches[0])

    def one_pass() -> None:
        for batch in batches:
            embed(batch)

    return take_sample(one_pass, wall=wall, own_cpu=own_cpu, machine_cpu=machine_cpu)


def measure_tracks[T](
    analyze: Callable[[T], object],
    tracks: Sequence[T],
    *,
    wall: Reader = time.perf_counter,
    own_cpu: Reader = own_cpu_seconds,
    machine_cpu: Reader = machine_cpu_seconds,
) -> Sample:
    """Take the sample of one pass of a system over the tracks, one track at a time.

    The system is given every track in order, each in a call of its own, and all those calls
    together are what is timed. Nothing of one track can then be done while another is
    worked on, as it could be if the system were handed all of them in one call.
    """

    def one_pass() -> None:
        for track in tracks:
            analyze(track)

    return take_sample(one_pass, wall=wall, own_cpu=own_cpu, machine_cpu=machine_cpu)


@cache
def _kernel() -> tuple[ctypes.CDLL, int, int]:
    """Give the system library, the port of this host and the port of this process.

    The library has the two calls `kernel_counts` makes declared. All three are made
    at the first call and kept, so a reading asks the kernel for the counts and nothing else.
    """
    library = ctypes.CDLL(None)
    library.mach_host_self.restype = ctypes.c_uint
    library.host_processor_info.restype = ctypes.c_int
    library.host_processor_info.argtypes = [
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint)),
        ctypes.POINTER(ctypes.c_uint),
    ]
    library.vm_deallocate.restype = ctypes.c_int
    library.vm_deallocate.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.c_size_t]
    task = ctypes.c_uint.in_dll(library, "mach_task_self_").value
    return library, library.mach_host_self(), task
