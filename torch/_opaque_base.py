class OpaqueBaseMeta(type):
    def __instancecheck__(cls, instance):
        if super().__instancecheck__(instance):
            return True

        if hasattr(instance, "real_obj"):
            from torch._library.fake_class_registry import FakeScriptObject

            if isinstance(instance, FakeScriptObject):
                return super().__instancecheck__(instance.real_obj)

        return False

    def __call__(cls, *args, **kwargs):
        from torch._library.opaque_object import is_opaque_reference_type

        if is_opaque_reference_type(cls):
            from torch.fx.experimental.proxy_tensor import _CURRENT_MAKE_FX_TRACER

            if _CURRENT_MAKE_FX_TRACER is not None:
                raise RuntimeError(
                    f"A reference-type opaque object ({cls.__name__}) was "
                    f"created during tracing (e.g. inside "
                    f"register_torch_dispatch). This would bake the object "
                    f"into the compiled graph as a constant with no guards, "
                    f"and might cause silent correctness errors on subsequent calls "
                    f"with different inputs. Please create the opaque object "
                    f"before torch.compile and pass it as an argument."
                )
        return super().__call__(*args, **kwargs)


class OpaqueBase(metaclass=OpaqueBaseMeta):
    pass
