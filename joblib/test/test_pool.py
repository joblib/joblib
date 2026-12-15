import copyreg
import io
import pickle

from joblib.test.common import with_multiprocessing
from joblib.testing import parametrize


@with_multiprocessing
@parametrize("protocol", [None, *range(pickle.HIGHEST_PROTOCOL + 1)])
def test_custom_pickler_reducers_are_local(monkeypatch, protocol):
    from joblib.pool import CustomizablePickler

    class Payload:
        pass

    options = {} if protocol is None else {"protocol": protocol}
    monkeypatch.setitem(
        copyreg.dispatch_table, Payload, lambda obj: (str, ("default",))
    )
    first = io.BytesIO()
    second = io.BytesIO()
    third = io.BytesIO()

    pickler = CustomizablePickler(
        first, {Payload: lambda obj: (str, ("first",))}, **options
    )
    another = CustomizablePickler(second, **options)
    another.register(Payload, lambda obj: (str, ("second",)))

    pickler.dump(Payload())
    another.dump(Payload())
    CustomizablePickler(third, **options).dump(Payload())

    assert pickle.loads(first.getvalue()) == "first"
    assert pickle.loads(second.getvalue()) == "second"
    assert pickle.loads(third.getvalue()) == "default"
    assert pickle.loads(pickle.dumps(Payload())) == "default"
