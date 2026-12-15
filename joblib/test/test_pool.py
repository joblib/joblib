import copyreg
import io
import pickle

from joblib.test.common import with_multiprocessing


class Payload:
    pass


@with_multiprocessing
def test_custom_pickler_reducers_are_local(monkeypatch):
    from joblib.pool import CustomizablePickler

    monkeypatch.setitem(
        copyreg.dispatch_table, Payload, lambda obj: (str, ("default",))
    )
    first = io.BytesIO()
    second = io.BytesIO()
    third = io.BytesIO()

    pickler = CustomizablePickler(first, {Payload: lambda obj: (str, ("first",))})
    another = CustomizablePickler(second)
    another.register(Payload, lambda obj: (str, ("second",)))

    pickler.dump(Payload())
    another.dump(Payload())
    CustomizablePickler(third).dump(Payload())

    assert pickle.loads(first.getvalue()) == "first"
    assert pickle.loads(second.getvalue()) == "second"
    assert pickle.loads(third.getvalue()) == "default"
    assert pickle.loads(pickle.dumps(Payload())) == "default"
